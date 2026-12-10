# ref-v3: vocative ya madds as munfasil

Status: ready-for-agent

dc5ab39c relabelled 4 vocative ya madds (2:179:5, 12:43:16, 27:18:9, 37:104:3) from muttasil to munfasil in
`packages/core/assets/ref-v3.json`, like the other 185. It was taken back out before SDK 2.4.0: `ref-v3.json` is
served immutable (one-year cache) at `https://tilawa.dev/v3/reference/ref-v3.json`, and SDK 2.2-2.3 check its sha256,
so new bytes need a new reference path (prepare-assets, the server, `REFERENCES` in `@tilawa/core`, and the Swift,
Kotlin and Flutter loaders). Until then Pronunciation Mode judges these 4 madds as muttasil (flagged under 1.60 madd
tabii), so a reciter who shortens them to 2 counts can get a false madd note.

Fold this into the next reference version.
