# Switch 1 & Switch 2 Save File Structure Reference (Cheat System Design Guide)

Generated from live `ryujinx-rust --inspect-save` analysis of real Switch 1 and Switch 2 saves:

| Title | Console | Save Type | Format / Magic | Notable Insight for Cheats |
|---|---|---|---|---|
| Super Mario Bros. Wonder (S1 & S2 Edition) | S1 / S2 | Account | `0x01020304` Nintendo EPD MurmurHash3 (`game_data.sav`, 25,876 B) | Identical schema across S1 (`010015100b514000`) & S2 (`040015100b514001`); coins/lives/badges live in heap mirror flushed via MurmurHash3 on save. |
| The Legend of Zelda: Breath of the Wild | S1 | Account | `0x0000471b` hash-keyed KV (`game_data.sav`, 1,027,208 B) + JPEG `caption.jpg` | Hash-table flags mirror live heap `GameDataMgr`; ideal for `dmnt:cht` pointer-chain cheats. |
| The Legend of Zelda: Tears of the Kingdom (S1 & S2 Edition) | S1 / S2 | Account | EPD `progress.sav` + JPEG photo album (`19.99 MB`) | Cross-gen compatible between S1 (`0100f2c0115b6000`) and S2 (`0400f2c0115b6001`); 64-bit pointer chains work identically in Ounce `dmnt:cht`. |
| Kirby and the Forgotten Land (S1 & S2 Edition) | S1 / S2 | Account | MessagePack (`83 a4 6d 65 74 61 ...`) in fixed 1 MiB slots (`file0..2`) | Self-describing msgpack keys (`meta`, `fmtVerMa...`) simplify locating Star Coins & Rare Stones in live RAM. |
| Animal Crossing: New Horizons | S1 | Device (`type=Device`) | Paired AES-CTR `main.dat` (`9.38 MB`) + `mainHeader.dat` (`768 B`, versioned `SaveRevision`) | Save revision must match game/patch version (e.g. bundled `Rev 9` XCI v1.8.0 vs v2.0.6 rev-28); runtime RAM cheats avoid save-header encryption entirely. |
| The Witcher 3: Complete Edition | S1 | Account | `NXZS` (`4e 58 5a 53`) + zlib (`78 da`) (`3.20 MB`) + PNG + `.req` | Compressed on disk, decompressed flat structs in heap — live `dmnt:cht` writes bypass zlib repack. |
| Luigi's Mansion 3 | S1 | Account | CRC-prefixed `LM1Ahotel.save` + offset-8 JPEG thumbnails | 8-byte checksum header verified on load; runtime RAM cheats preserve save integrity automatically. |
