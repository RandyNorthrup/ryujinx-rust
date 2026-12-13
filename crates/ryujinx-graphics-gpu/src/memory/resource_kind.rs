/// Kind of a GPU resource.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResourceKind {
    /// Not a resource.
    None,
    /// Buffer resource.
    Buffer,
    /// Texture resource.
    Texture,
    /// Resource pool.
    Pool,
}
