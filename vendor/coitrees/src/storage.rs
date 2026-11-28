// LOGIC PATCH (ballista-genomics): this whole module is an addition to coitrees 0.4.0 (see
// vendor/PATCH.md, "LOGIC PATCHES"). A tree's nodes are held either in an owned `Vec` (as
// upstream) or in a shared, read-only byte buffer - an index file mapped into memory and used
// by every task of a process without a copy. The tree algorithms receive the nodes as a slice
// `&[IntervalNode]` in both cases and are not changed.

use std::fmt;
use std::mem::{align_of, size_of, MaybeUninit};
use std::ops::Deref;
use std::sync::Arc;

/// The nodes of a tree: owned (built here) or borrowed from a shared buffer.
pub(crate) enum NodeStorage<N> {
    Owned(Vec<N>),
    Borrowed {
        /// Keeps the bytes alive; never written.
        _buf: Arc<dyn AsRef<[u8]> + Send + Sync>,
        ptr: *const N,
        len: usize,
    },
}

impl<N> Deref for NodeStorage<N> {
    type Target = [N];

    #[inline(always)]
    fn deref(&self) -> &[N] {
        match self {
            NodeStorage::Owned(nodes) => nodes,
            // SAFETY: `borrow_nodes` checked that `len` nodes starting at `ptr` lie inside the
            // buffer and that `ptr` is aligned; `_buf` keeps the buffer alive and immutable.
            NodeStorage::Borrowed { ptr, len, .. } => unsafe { std::slice::from_raw_parts(*ptr, *len) },
        }
    }
}

impl<N: Clone> Clone for NodeStorage<N> {
    fn clone(&self) -> Self {
        match self {
            NodeStorage::Owned(nodes) => NodeStorage::Owned(nodes.clone()),
            NodeStorage::Borrowed { _buf, ptr, len } => {
                NodeStorage::Borrowed { _buf: Arc::clone(_buf), ptr: *ptr, len: *len }
            }
        }
    }
}

// SAFETY: borrowed nodes are only read, and the buffer that holds them is `Send + Sync`.
unsafe impl<N: Send + Sync> Send for NodeStorage<N> {}
unsafe impl<N: Send + Sync> Sync for NodeStorage<N> {}

/// The shape of a tree next to its node bytes (`node_bytes`): enough to use the bytes as the
/// tree again (`from_borrowed`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawParts {
    /// Nodes in the node array.
    pub node_count: usize,
    /// Intervals in the tree.
    pub len: usize,
    pub root_idx: usize,
    pub height: usize,
}

/// Node bytes inside a shared buffer: `parts.node_count` nodes starting at `offset`.
#[derive(Clone)]
pub struct BorrowedParts {
    /// The buffer must return the same bytes on every call and outlive every tree built on it
    /// (the tree keeps a reference).
    pub buf: Arc<dyn AsRef<[u8]> + Send + Sync>,
    pub offset: usize,
    pub parts: RawParts,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BorrowError {
    /// The nodes would start at an address not aligned for the node type (an Arrow IPC reader
    /// without `require_alignment`, a wrong offset).
    Misaligned { address: usize, align: usize },
    /// The buffer is shorter than the nodes.
    OutOfBounds { needed: usize, available: usize },
    /// The root index is outside the node array.
    BadRoot { root_idx: usize, node_count: usize },
}

impl fmt::Display for BorrowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BorrowError::Misaligned { address, align } => {
                write!(f, "tree nodes at address {address:#x} are not aligned to {align} bytes")
            }
            BorrowError::OutOfBounds { needed, available } => {
                write!(f, "tree nodes need {needed} bytes, the buffer has {available}")
            }
            BorrowError::BadRoot { root_idx, node_count } => {
                write!(f, "tree root {root_idx} outside {node_count} nodes")
            }
        }
    }
}

impl std::error::Error for BorrowError {}

/// Borrowed storage over `parts`, after checking bounds, alignment and the root.
pub(crate) fn borrow_nodes<N>(parts: BorrowedParts) -> Result<NodeStorage<N>, BorrowError> {
    let bytes: &[u8] = (*parts.buf).as_ref();
    let count = parts.parts.node_count;
    let needed = count
        .checked_mul(size_of::<N>())
        .and_then(|n| n.checked_add(parts.offset))
        .unwrap_or(usize::MAX);
    if needed > bytes.len() {
        return Err(BorrowError::OutOfBounds { needed, available: bytes.len() });
    }
    let ptr = bytes[parts.offset..].as_ptr();
    if (ptr as usize) % align_of::<N>() != 0 {
        return Err(BorrowError::Misaligned { address: ptr as usize, align: align_of::<N>() });
    }
    if count > 0 && parts.parts.root_idx >= count {
        return Err(BorrowError::BadRoot { root_idx: parts.parts.root_idx, node_count: count });
    }
    Ok(NodeStorage::Borrowed { _buf: parts.buf, ptr: ptr as *const N, len: count })
}

/// The memory image of `nodes`: each node is written field by field (`image`) into a zeroed
/// node, so the padding bytes between fields are zeros rather than uninitialized memory, and
/// then copied out. A copy, made only when an index is written.
pub(crate) fn image_bytes<N>(nodes: &[N], image: impl Fn(&N, *mut N)) -> Vec<u8> {
    let size = size_of::<N>();
    let mut out = vec![0u8; nodes.len() * size];
    for (node, chunk) in nodes.iter().zip(out.chunks_exact_mut(size.max(1))) {
        let mut img = MaybeUninit::<N>::zeroed();
        image(node, img.as_mut_ptr());
        // SAFETY: every byte of `img` is initialized: zeroed first, then fields written over.
        unsafe { std::ptr::copy_nonoverlapping(img.as_ptr() as *const u8, chunk.as_mut_ptr(), size) };
    }
    out
}
