//! Typed errors for the `OpenCL` runtime loader and queries.
//!
//! Every failure the loader can produce is one of these variants; nothing in
//! this crate panics on driver-supplied data.

use std::fmt;

/// Errors from loading the `OpenCL` ICD loader or querying it.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The `OpenCL` loader library (`libOpenCL.so.1` / `OpenCL.dll`) is absent.
    RuntimeNotFound(String),
    /// A required symbol could not be resolved in the loader library.
    SymbolMissing(&'static str),
    /// An `OpenCL` call returned a non-success code.
    ClCall {
        /// Short name of the `OpenCL` entry point that failed.
        function: &'static str,
        /// Raw `cl_int` result code.
        code: i32,
    },
    /// A returned handle was null where the API contracts a valid handle.
    NullHandle(&'static str),
    /// Driver-supplied bytes did not match the expected shape.
    MalformedInfo(&'static str),
    /// Driver-supplied text was not valid UTF-8.
    InvalidUtf8(&'static str),
    /// A size reported by the driver disagrees with the buffer we allocated.
    SizeMismatch(&'static str),
    /// Host architecture cannot satisfy a stated assumption (e.g. big-endian).
    UnsupportedHost(&'static str),
    /// Program compilation failed; carries the driver build log.
    BuildFailed(String),
    /// Graph root is unsupported (carries the classification reasons).
    UnsupportedGraph(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RuntimeNotFound(msg) => write!(f, "OpenCL runtime not found: {msg}"),
            Self::SymbolMissing(name) => write!(f, "OpenCL symbol missing: {name}"),
            Self::ClCall { function, code } => {
                write!(f, "OpenCL call {function} failed with code {code}")
            }
            Self::NullHandle(what) => write!(f, "null OpenCL handle for {what}"),
            Self::MalformedInfo(what) => write!(f, "malformed OpenCL info for {what}"),
            Self::InvalidUtf8(what) => write!(f, "invalid UTF-8 in OpenCL info for {what}"),
            Self::SizeMismatch(what) => write!(f, "size mismatch in OpenCL info for {what}"),
            Self::UnsupportedHost(what) => write!(f, "unsupported host for {what}"),
            Self::BuildFailed(log) => write!(f, "OpenCL program build failed: {log}"),
            Self::UnsupportedGraph(msg) => write!(f, "unsupported graph root: {msg}"),
        }
    }
}

impl std::error::Error for Error {}

/// Convenience alias used across the crate.
pub type Result<T> = std::result::Result<T, Error>;
