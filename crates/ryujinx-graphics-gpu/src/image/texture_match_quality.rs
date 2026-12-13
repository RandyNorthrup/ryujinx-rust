/// Quality of a texture match.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum TextureMatchQuality {
    /// No match.
    NoMatch = 0,
    /// Match via format alias.
    FormatAlias = 1,
    /// Perfect match.
    Perfect = 2,
}
