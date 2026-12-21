// SPDX-FileCopyrightText: 2026 RhaiX's Contributors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! AARC (Atomic Automatic Reference Counting) + Bacon-Rajan Cycle Collector (Trial Deletion).
//!
//! - **Acyclic fast-path:** `Str` and `BigInt` never enter the purple buffer and are reclaimed
//!   immediately when `atomic_rc` reaches 0.
//! - **Copy-on-Write (`Array`, `Map`):** Preserves Rhai's value semantics by mutating in-place
//!   when `rc == 1` and cloning only when shared (`rc > 1`).
//! - **Synchronous Cycle Collection (`Shared` cells & nested graphs):** Uses synchronous
//!   Bacon-Rajan 3-phase Trial Deletion (`MarkGray` → `Scan` / `ScanBlack` → `CollectWhite`)
//!   over a shadow `trial_rc` map without background collector threads.

use std::sync::atomic::{AtomicU32, Ordering};

use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::value::{ObjId, Value};

/// Bacon-Rajan node colors.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Color {
    /// In use or free.
    Black = 0,
    /// Possible member of a garbage cycle (trial-deleted).
    Gray = 1,
    /// Confirmed garbage cycle member ready to be reclaimed.
    White = 2,
    /// Possible root of a garbage cycle (buffered).
    Purple = 3,
}

impl Color {
    const fn from_u8(raw: u8) -> Self {
        match raw & 0b11 {
            1 => Self::Gray,
            2 => Self::White,
            3 => Self::Purple,
            _ => Self::Black,
        }
    }
}

/// Heap-allocated payload managed by [`AarcHeap`].
#[derive(Debug, Clone)]
pub enum HeapPayload {
    /// Heap-allocated UTF-8 string (acyclic).
    Str(String),
    /// 64-bit integer outside the 48-bit inline NaN-box range (acyclic).
    BigInt(i64),
    /// Rhai Copy-on-Write array.
    Array(Vec<Value>),
    /// Rhai Copy-on-Write object map.
    Map(FxHashMap<String, Value>),
    /// Mutable shared cell (e.g. Rhai `Shared<Dynamic>` / closure capture — cycle-capable).
    Shared(Value),
    /// Closure referencing compiled function `fn_id` and its captured `Shared` / value cells.
    Closure {
        /// Index into `CompiledModule::functions`.
        fn_id: u16,
        /// Captured environment values (typically `Shared` cells).
        captures: Vec<Value>,
    },
}

impl HeapPayload {
    /// Returns `true` if this payload can never contain references to other heap objects.
    #[must_use]
    pub const fn is_acyclic(&self) -> bool {
        matches!(self, Self::Str(_) | Self::BigInt(_))
    }

    fn collect_children(&self, out: &mut SmallVec<[ObjId; 8]>) {
        match self {
            Self::Str(_) | Self::BigInt(_) => {}
            Self::Array(items) => {
                for v in items {
                    if let Some(id) = v.as_obj() {
                        out.push(id);
                    }
                }
            }
            Self::Map(map) => {
                for v in map.values() {
                    if let Some(id) = v.as_obj() {
                        out.push(id);
                    }
                }
            }
            Self::Shared(v) => {
                if let Some(id) = v.as_obj() {
                    out.push(id);
                }
            }
            Self::Closure { captures, .. } => {
                for v in captures {
                    if let Some(id) = v.as_obj() {
                        out.push(id);
                    }
                }
            }
        }
    }
}

/// Compact AARC header + payload slot.
#[derive(Debug)]
struct HeapSlot {
    /// Atomic strong reference count.
    rc: AtomicU32,
    /// Packed metadata: `[color:2 | buffered:1 | acyclic:1]`.
    meta: AtomicU32,
    /// Stored payload.
    payload: HeapPayload,
}

impl HeapSlot {
    fn new(payload: HeapPayload) -> Self {
        let acyclic_bit = u32::from(payload.is_acyclic()) << 3;
        Self {
            rc: AtomicU32::new(1),
            meta: AtomicU32::new(acyclic_bit),
            payload,
        }
    }

    fn rc(&self) -> u32 {
        self.rc.load(Ordering::Acquire)
    }

    fn color(&self) -> Color {
        Color::from_u8((self.meta.load(Ordering::Acquire) & 0b11) as u8)
    }

    fn set_color(&self, color: Color) {
        let cur = self.meta.load(Ordering::Acquire);
        let next = (cur & !0b11) | u32::from(color as u8);
        self.meta.store(next, Ordering::Release);
    }

    fn is_buffered(&self) -> bool {
        (self.meta.load(Ordering::Acquire) & (1 << 2)) != 0
    }

    fn set_buffered(&self, buffered: bool) {
        let cur = self.meta.load(Ordering::Acquire);
        let next = if buffered {
            cur | (1 << 2)
        } else {
            cur & !(1 << 2)
        };
        self.meta.store(next, Ordering::Release);
    }

    fn is_acyclic(&self) -> bool {
        (self.meta.load(Ordering::Acquire) & (1 << 3)) != 0
    }
}

/// Page/slab-backed AARC heap with Bacon-Rajan cycle collection.
#[derive(Debug, Default)]
pub struct AarcHeap {
    slots: Vec<Option<HeapSlot>>,
    free_list: Vec<u32>,
    purple_roots: Vec<ObjId>,
    live_count: usize,
    total_cycles_collected: usize,
}

impl AarcHeap {
    /// Creates a new empty AARC heap.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of currently live heap objects.
    #[must_use]
    pub const fn live_count(&self) -> usize {
        self.live_count
    }

    /// Returns the cumulative number of cyclic objects reclaimed by Bacon-Rajan collection.
    #[must_use]
    pub const fn total_cycles_collected(&self) -> usize {
        self.total_cycles_collected
    }

    /// Allocates a new heap object with `rc = 1` and returns its [`ObjId`].
    pub fn alloc(&mut self, payload: HeapPayload) -> ObjId {
        let slot = HeapSlot::new(payload);
        self.live_count += 1;
        if let Some(idx) = self.free_list.pop() {
            self.slots[idx as usize] = Some(slot);
            ObjId(idx)
        } else {
            let idx = u32::try_from(self.slots.len()).unwrap_or(u32::MAX);
            self.slots.push(Some(slot));
            ObjId(idx)
        }
    }

    /// Allocates a [`Value`] from an arbitrary `i64` (inline 48-bit when possible, `BigInt` otherwise).
    pub fn value_from_int(&mut self, n: i64) -> Value {
        Value::from_inline_int(n)
            .unwrap_or_else(|| Value::from_obj(self.alloc(HeapPayload::BigInt(n))))
    }

    /// Reads an `i64` from either an inline 48-bit [`Value`] or a heap `BigInt`.
    #[must_use]
    pub fn as_int(&self, val: Value) -> Option<i64> {
        if let Some(i) = val.as_inline_int() {
            return Some(i);
        }
        let id = val.as_obj()?;
        match self.get(id)? {
            HeapPayload::BigInt(i) => Some(*i),
            _ => None,
        }
    }

    /// Borrows the payload for `id`.
    #[must_use]
    pub fn get(&self, id: ObjId) -> Option<&HeapPayload> {
        self.slots
            .get(id.0 as usize)
            .and_then(Option::as_ref)
            .map(|s| &s.payload)
    }

    /// Increments the atomic reference count of `val` if it is a heap object.
    pub fn inc_value(&self, val: Value) {
        if let Some(id) = val.as_obj() {
            self.inc_ref(id);
        }
    }

    /// Decrements the atomic reference count of `val` if it is a heap object.
    pub fn dec_value(&mut self, val: Value) {
        if let Some(id) = val.as_obj() {
            self.dec_ref(id);
        }
    }

    /// Increments `rc` of `id` and marks it `Black`.
    pub fn inc_ref(&self, id: ObjId) {
        if let Some(Some(slot)) = self.slots.get(id.0 as usize) {
            slot.rc.fetch_add(1, Ordering::Relaxed);
            slot.set_color(Color::Black);
        }
    }

    /// Decrements `rc` of `id`. Frees immediately on `rc == 0`; otherwise buffers as `Purple`
    /// if the object is cycle-capable.
    pub fn dec_ref(&mut self, id: ObjId) {
        let Some(Some(slot)) = self.slots.get(id.0 as usize) else {
            return;
        };
        let prev = slot.rc.fetch_sub(1, Ordering::AcqRel);
        if prev <= 1 {
            self.release(id);
        } else if !slot.is_acyclic() {
            self.possible_root(id);
        }
    }

    /// Copy-on-Write helper for `Array` mutation: mutates in place if `rc == 1`, otherwise clones.
    pub fn array_push_cow(&mut self, arr_id: ObjId, item: Value) -> Option<ObjId> {
        self.inc_value(item);
        let rc = self.slots.get(arr_id.0 as usize)?.as_ref()?.rc();
        if rc == 1 {
            if let Some(Some(slot)) = self.slots.get_mut(arr_id.0 as usize) {
                if let HeapPayload::Array(vec) = &mut slot.payload {
                    vec.push(item);
                    return Some(arr_id);
                }
            }
            return None;
        }
        let cloned = match self.get(arr_id)? {
            HeapPayload::Array(vec) => {
                let mut next = vec.clone();
                for &v in &next {
                    self.inc_value(v);
                }
                next.push(item);
                next
            }
            _ => return None,
        };
        self.dec_ref(arr_id);
        Some(self.alloc(HeapPayload::Array(cloned)))
    }

    /// Copy-on-Write helper for `Array::pop`: pops in place if `rc == 1`, otherwise clones.
    ///
    /// Returns `(updated_arr_id, popped_value)` where `popped_value` has its reference count
    /// transferred to the caller (or [`Value::UNIT`] if empty).
    pub fn array_pop_cow(&mut self, arr_id: ObjId) -> Option<(ObjId, Value)> {
        let rc = self.slots.get(arr_id.0 as usize)?.as_ref()?.rc();
        if rc == 1 {
            if let Some(Some(slot)) = self.slots.get_mut(arr_id.0 as usize) {
                if let HeapPayload::Array(vec) = &mut slot.payload {
                    let popped = vec.pop().unwrap_or(Value::UNIT);
                    return Some((arr_id, popped));
                }
            }
            return None;
        }
        let (cloned, popped) = match self.get(arr_id)? {
            HeapPayload::Array(vec) => {
                let mut next = vec.clone();
                let popped = next.pop().unwrap_or(Value::UNIT);
                for &v in &next {
                    self.inc_value(v);
                }
                self.inc_value(popped);
                (next, popped)
            }
            _ => return None,
        };
        self.dec_ref(arr_id);
        Some((self.alloc(HeapPayload::Array(cloned)), popped))
    }

    /// Copy-on-Write helper for `Array` index assignment (`arr[idx] = val`).
    ///
    /// Consumes one reference on `arr_id` and returns an owned [`ObjId`] to the updated array,
    /// or `None` if `arr_id` is not an array or `index` is out of bounds.
    pub fn array_set_cow(&mut self, arr_id: ObjId, index: usize, new_val: Value) -> Option<ObjId> {
        let rc = self.slots.get(arr_id.0 as usize)?.as_ref()?.rc();
        if rc == 1 {
            self.inc_value(new_val);
            let old = if let Some(Some(slot)) = self.slots.get_mut(arr_id.0 as usize) {
                if let HeapPayload::Array(vec) = &mut slot.payload {
                    if let Some(elem) = vec.get_mut(index) {
                        std::mem::replace(elem, new_val)
                    } else {
                        self.dec_value(new_val);
                        return None;
                    }
                } else {
                    self.dec_value(new_val);
                    return None;
                }
            } else {
                self.dec_value(new_val);
                return None;
            };
            self.dec_value(old);
            return Some(arr_id);
        }
        let cloned = match self.get(arr_id)? {
            HeapPayload::Array(vec) if index < vec.len() => {
                let mut next = vec.clone();
                for (i, &v) in next.iter().enumerate() {
                    if i != index {
                        self.inc_value(v);
                    }
                }
                self.inc_value(new_val);
                next[index] = new_val;
                next
            }
            _ => return None,
        };
        self.dec_ref(arr_id);
        Some(self.alloc(HeapPayload::Array(cloned)))
    }

    /// Copy-on-Write helper for `Map` key assignment (`map[key] = val` / `map.key = val`).
    ///
    /// Consumes one reference on `map_id` and returns an owned [`ObjId`] to the updated map.
    pub fn map_set_cow(&mut self, map_id: ObjId, key: String, new_val: Value) -> Option<ObjId> {
        let rc = self.slots.get(map_id.0 as usize)?.as_ref()?.rc();
        if rc == 1 {
            self.inc_value(new_val);
            let prev = if let Some(Some(slot)) = self.slots.get_mut(map_id.0 as usize) {
                if let HeapPayload::Map(map) = &mut slot.payload {
                    map.insert(key, new_val)
                } else {
                    self.dec_value(new_val);
                    return None;
                }
            } else {
                self.dec_value(new_val);
                return None;
            };
            if let Some(old) = prev {
                self.dec_value(old);
            }
            return Some(map_id);
        }
        let cloned = match self.get(map_id)? {
            HeapPayload::Map(map) => {
                let mut next = map.clone();
                for (k, &v) in &next {
                    if k != &key {
                        self.inc_value(v);
                    }
                }
                self.inc_value(new_val);
                next.insert(key, new_val);
                next
            }
            _ => return None,
        };
        self.dec_ref(map_id);
        Some(self.alloc(HeapPayload::Map(cloned)))
    }

    /// Updates a `Shared` cell in place, properly maintaining AARC reference counts.
    pub fn shared_set(&mut self, shared_id: ObjId, new_val: Value) -> bool {
        self.inc_value(new_val);
        let old_val = if let Some(Some(slot)) = self.slots.get_mut(shared_id.0 as usize) {
            if let HeapPayload::Shared(inner) = &mut slot.payload {
                std::mem::replace(inner, new_val)
            } else {
                self.dec_value(new_val);
                return false;
            }
        } else {
            self.dec_value(new_val);
            return false;
        };
        self.dec_value(old_val);
        true
    }

    /// Runs the 3-phase Bacon-Rajan Cycle Collector (`MarkRoots` → `ScanRoots` → `CollectRoots`)
    /// using a shadow `trial_rc` table so live `atomic_rc` values are never mutated during trial
    /// deletion. Returns the number of reclaimed cyclic objects.
    pub fn collect_cycles(&mut self) -> usize {
        let mut trial_rc: FxHashMap<ObjId, isize> = FxHashMap::default();
        self.mark_roots(&mut trial_rc);
        self.scan_roots(&mut trial_rc);
        let collected = self.collect_roots();
        self.total_cycles_collected += collected;
        collected
    }

    fn possible_root(&mut self, id: ObjId) {
        if let Some(Some(slot)) = self.slots.get(id.0 as usize) {
            if slot.color() != Color::Purple {
                slot.set_color(Color::Purple);
                if !slot.is_buffered() {
                    slot.set_buffered(true);
                    self.purple_roots.push(id);
                }
            }
        }
    }

    fn release(&mut self, id: ObjId) {
        let mut children = SmallVec::new();
        if let Some(Some(slot)) = self.slots.get(id.0 as usize) {
            slot.payload.collect_children(&mut children);
        }
        // Clear slot first to break any self-loops before recursing.
        if let Some(entry) = self.slots.get_mut(id.0 as usize) {
            if entry.take().is_some() {
                self.live_count = self.live_count.saturating_sub(1);
                self.free_list.push(id.0);
            }
        }
        for child in children {
            self.dec_ref(child);
        }
    }

    fn mark_roots(&mut self, trial_rc: &mut FxHashMap<ObjId, isize>) {
        let roots = std::mem::take(&mut self.purple_roots);
        let mut kept = Vec::with_capacity(roots.len());
        for id in roots {
            let Some(Some(slot)) = self.slots.get(id.0 as usize) else {
                continue;
            };
            if slot.color() == Color::Purple {
                self.mark_gray(id, trial_rc);
                kept.push(id);
            } else {
                slot.set_buffered(false);
            }
        }
        self.purple_roots = kept;
    }

    fn mark_gray(&self, id: ObjId, trial_rc: &mut FxHashMap<ObjId, isize>) {
        let Some(Some(slot)) = self.slots.get(id.0 as usize) else {
            return;
        };
        if slot.color() == Color::Gray {
            return;
        }
        slot.set_color(Color::Gray);
        trial_rc
            .entry(id)
            .or_insert_with(|| isize::try_from(slot.rc()).unwrap_or(isize::MAX));

        let mut children = SmallVec::new();
        slot.payload.collect_children(&mut children);
        for child in children {
            if let Some(Some(cslot)) = self.slots.get(child.0 as usize) {
                let entry = trial_rc
                    .entry(child)
                    .or_insert_with(|| isize::try_from(cslot.rc()).unwrap_or(isize::MAX));
                *entry -= 1;
                self.mark_gray(child, trial_rc);
            }
        }
    }

    fn scan_roots(&self, trial_rc: &mut FxHashMap<ObjId, isize>) {
        for &id in &self.purple_roots {
            self.scan(id, trial_rc);
        }
    }

    fn scan(&self, id: ObjId, trial_rc: &mut FxHashMap<ObjId, isize>) {
        let Some(Some(slot)) = self.slots.get(id.0 as usize) else {
            return;
        };
        if slot.color() != Color::Gray {
            return;
        }
        let rc_est = trial_rc
            .get(&id)
            .copied()
            .unwrap_or_else(|| isize::try_from(slot.rc()).unwrap_or(0));
        if rc_est > 0 {
            self.scan_black(id, trial_rc);
        } else {
            slot.set_color(Color::White);
            let mut children = SmallVec::new();
            slot.payload.collect_children(&mut children);
            for child in children {
                self.scan(child, trial_rc);
            }
        }
    }

    fn scan_black(&self, id: ObjId, trial_rc: &mut FxHashMap<ObjId, isize>) {
        let Some(Some(slot)) = self.slots.get(id.0 as usize) else {
            return;
        };
        slot.set_color(Color::Black);
        let mut children = SmallVec::new();
        slot.payload.collect_children(&mut children);
        for child in children {
            if let Some(entry) = trial_rc.get_mut(&child) {
                *entry += 1;
            }
            if let Some(Some(cslot)) = self.slots.get(child.0 as usize) {
                if cslot.color() != Color::Black {
                    self.scan_black(child, trial_rc);
                }
            }
        }
    }

    fn collect_roots(&mut self) -> usize {
        let roots = std::mem::take(&mut self.purple_roots);
        let mut white_nodes = Vec::new();
        for id in roots {
            if let Some(Some(slot)) = self.slots.get(id.0 as usize) {
                slot.set_buffered(false);
                self.gather_white(id, &mut white_nodes);
            }
        }

        let reclaimed = white_nodes.len();
        for id in white_nodes {
            if let Some(entry) = self.slots.get_mut(id.0 as usize) {
                if entry.take().is_some() {
                    self.live_count = self.live_count.saturating_sub(1);
                    self.free_list.push(id.0);
                }
            }
        }
        reclaimed
    }

    fn gather_white(&self, id: ObjId, out: &mut Vec<ObjId>) {
        let Some(Some(slot)) = self.slots.get(id.0 as usize) else {
            return;
        };
        if slot.color() == Color::White && !slot.is_buffered() {
            slot.set_color(Color::Black);
            out.push(id);
            let mut children = SmallVec::new();
            slot.payload.collect_children(&mut children);
            for child in children {
                self.gather_white(child, out);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn acyclic_strings_free_immediately_without_purple_buffer() {
        let mut heap = AarcHeap::new();
        let s = heap.alloc(HeapPayload::Str("hello".to_owned()));
        assert_eq!(heap.live_count(), 1);
        heap.dec_ref(s);
        assert_eq!(heap.live_count(), 0);
        assert_eq!(heap.collect_cycles(), 0);
    }

    #[test]
    fn cow_array_preserves_original_rhai_value_semantics() {
        let mut heap = AarcHeap::new();
        let a = heap.alloc(HeapPayload::Array(vec![
            Value::from_inline_int(1).unwrap_or(Value::UNIT)
        ]));
        // `let b = a;` -> rc becomes 2
        heap.inc_ref(a);
        // `b.push(2);` -> CoW clones into a new ObjId
        let b = heap.array_push_cow(a, Value::from_inline_int(2).unwrap_or(Value::UNIT));
        assert!(b.is_some());
        if let Some(b_id) = b {
            assert_ne!(a, b_id);
            if let Some(HeapPayload::Array(orig)) = heap.get(a) {
                assert_eq!(orig.len(), 1);
            }
            if let Some(HeapPayload::Array(mutated)) = heap.get(b_id) {
                assert_eq!(mutated.len(), 2);
            }
            heap.dec_ref(a);
            heap.dec_ref(b_id);
        }
        assert_eq!(heap.live_count(), 0);
    }

    #[test]
    fn bacon_rajan_reclaims_shared_cycle_and_preserves_live_cycle() {
        let mut heap = AarcHeap::new();
        // Garbage cycle: a <-> b
        let a = heap.alloc(HeapPayload::Shared(Value::UNIT));
        let b = heap.alloc(HeapPayload::Shared(Value::from_obj(a)));
        heap.inc_ref(a);
        assert!(heap.shared_set(a, Value::from_obj(b)));
        // Drop both stack roots; rc(a) == 1 (from b), rc(b) == 1 (from a)
        heap.dec_ref(a);
        heap.dec_ref(b);
        assert_eq!(heap.live_count(), 2);

        // Live cycle: c <-> d (stack still holds `c`)
        let c = heap.alloc(HeapPayload::Shared(Value::UNIT));
        let d = heap.alloc(HeapPayload::Shared(Value::from_obj(c)));
        heap.inc_ref(c);
        assert!(heap.shared_set(c, Value::from_obj(d)));
        heap.dec_ref(d); // drop d's stack root, keep c's stack root!

        let collected = heap.collect_cycles();
        assert_eq!(collected, 2);
        assert_eq!(heap.live_count(), 2); // c and d survived!
        assert!(heap.get(c).is_some());
        assert!(heap.get(d).is_some());
    }
}
