//! Shared attention layouts, masking modes and tensor descriptors.
use std::ffi::c_void;

use crate::norm::DType;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MhaMaskMode {
    NonCausal,
    Causal,
    Custom,
    MultiItemScoring,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MhaQkvLayout {
    Nhd,
    Hnd,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MhaPosEncodingMode {
    None,
    RoPELlama,
    ALiBi,
}

#[derive(Debug, Clone, Copy)]
pub struct MhaTensor1DU8Desc {
    pub ptr: *const c_void,
    pub len: i64,
    pub stride: i64,
    pub device_id: i32,
}

#[derive(Debug, Clone, Copy)]
pub struct MhaTensor1DF32Desc {
    pub ptr: *const c_void,
    pub len: i64,
    pub stride: i64,
    pub device_id: i32,
}

#[derive(Debug, Clone, Copy)]
pub struct MhaTensor2DF32Desc {
    pub ptr: *const c_void,
    pub rows: i64,
    pub cols: i64,
    pub stride_row: i64,
    pub stride_col: i64,
    pub device_id: i32,
}

#[derive(Debug, Clone, Copy)]
pub struct MhaTensor3DDesc {
    pub ptr: *const c_void,
    pub dim0: i64,
    pub dim1: i64,
    pub dim2: i64,
    pub stride0: i64,
    pub stride1: i64,
    pub stride2: i64,
    pub dtype: DType,
    pub device_id: i32,
}
