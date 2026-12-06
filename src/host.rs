// SPDX-FileCopyrightText: 2026 RhaiX's Contributors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Rust host function registry (`Engine::register_fn`) for `RhaiX`.

use crate::dynamic::{Dynamic, FromDynamic};
use crate::error::RhaiXError;

/// Type-erased host callback invoked by `Opcode::CallNative`.
pub type NativeCallback = Box<dyn Fn(&[Dynamic]) -> Result<Dynamic, RhaiXError> + Send + Sync>;

/// Converts a Rust function return type into `Result<Dynamic, RhaiXError>`.
pub trait IntoNativeResult {
    /// Converts `self` into a VM return result.
    ///
    /// # Errors
    ///
    /// Propagates any [`RhaiXError`] returned by fallible host functions.
    fn into_native_result(self) -> Result<Dynamic, RhaiXError>;
}

impl<T: Into<Dynamic>> IntoNativeResult for T {
    fn into_native_result(self) -> Result<Dynamic, RhaiXError> {
        Ok(self.into())
    }
}

impl<T: Into<Dynamic>> IntoNativeResult for Result<T, RhaiXError> {
    fn into_native_result(self) -> Result<Dynamic, RhaiXError> {
        self.map(Into::into)
    }
}

/// Trait implemented for 0-to-4-argument Rust closures registered via [`crate::Engine::register_fn`].
pub trait RegisterNativeFn<Args, Ret>: Send + Sync + 'static {
    /// Wraps `self` into a type-erased [`NativeCallback`].
    fn into_callback(self) -> NativeCallback;
}

fn check_arity(expected: usize, got: usize) -> Result<(), RhaiXError> {
    if expected == got {
        Ok(())
    } else {
        Err(RhaiXError::Runtime {
            message: format!("native function expected {expected} argument(s), got {got}"),
        })
    }
}

impl<F, R> RegisterNativeFn<(), R> for F
where
    F: Fn() -> R + Send + Sync + 'static,
    R: IntoNativeResult,
{
    fn into_callback(self) -> NativeCallback {
        Box::new(move |args| {
            check_arity(0, args.len())?;
            self().into_native_result()
        })
    }
}

impl<F, A1, R> RegisterNativeFn<(A1,), R> for F
where
    F: Fn(A1) -> R + Send + Sync + 'static,
    A1: FromDynamic,
    R: IntoNativeResult,
{
    fn into_callback(self) -> NativeCallback {
        Box::new(move |args| {
            check_arity(1, args.len())?;
            let a1 = A1::from_dynamic(args[0].clone())?;
            self(a1).into_native_result()
        })
    }
}

impl<F, A1, A2, R> RegisterNativeFn<(A1, A2), R> for F
where
    F: Fn(A1, A2) -> R + Send + Sync + 'static,
    A1: FromDynamic,
    A2: FromDynamic,
    R: IntoNativeResult,
{
    fn into_callback(self) -> NativeCallback {
        Box::new(move |args| {
            check_arity(2, args.len())?;
            let a1 = A1::from_dynamic(args[0].clone())?;
            let a2 = A2::from_dynamic(args[1].clone())?;
            self(a1, a2).into_native_result()
        })
    }
}

impl<F, A1, A2, A3, R> RegisterNativeFn<(A1, A2, A3), R> for F
where
    F: Fn(A1, A2, A3) -> R + Send + Sync + 'static,
    A1: FromDynamic,
    A2: FromDynamic,
    A3: FromDynamic,
    R: IntoNativeResult,
{
    fn into_callback(self) -> NativeCallback {
        Box::new(move |args| {
            check_arity(3, args.len())?;
            let a1 = A1::from_dynamic(args[0].clone())?;
            let a2 = A2::from_dynamic(args[1].clone())?;
            let a3 = A3::from_dynamic(args[2].clone())?;
            self(a1, a2, a3).into_native_result()
        })
    }
}

impl<F, A1, A2, A3, A4, R> RegisterNativeFn<(A1, A2, A3, A4), R> for F
where
    F: Fn(A1, A2, A3, A4) -> R + Send + Sync + 'static,
    A1: FromDynamic,
    A2: FromDynamic,
    A3: FromDynamic,
    A4: FromDynamic,
    R: IntoNativeResult,
{
    fn into_callback(self) -> NativeCallback {
        Box::new(move |args| {
            check_arity(4, args.len())?;
            let a1 = A1::from_dynamic(args[0].clone())?;
            let a2 = A2::from_dynamic(args[1].clone())?;
            let a3 = A3::from_dynamic(args[2].clone())?;
            let a4 = A4::from_dynamic(args[3].clone())?;
            self(a1, a2, a3, a4).into_native_result()
        })
    }
}
