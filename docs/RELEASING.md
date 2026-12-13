# Releasing

Adapted from the release notes of the author's other extensions
(`hy-memory-gufo-extension`, `unlimited-svg-gufo-extension`). A release is
proposed only after the exact source revision, the installed module and the
model checks have passed the gates in [QUALITY.md](QUALITY.md). Every number in
the README, QUALITY and the registry pull request traces to a file under
`docs/artifacts/` (JSON with a schema id, host paths scrubbed) or to a kit
output directory recorded in `docs/STATUS.md`.

Two releases, one extension, one registry pull request: **0.1.0** (text, and
image input only if V1 to V3 pass on the device) and **0.2.0** (adds the
Jacobian lens; developed on a `lens` branch and merged with the 0.1.0 tree
after 0.1.0 was filed). The public history is one commit per release: 0.1.0 is
a single commit, and 0.2.0 is one commit whose parent is the 0.1.0 commit. The
0.2.0 release is added to the branch of the 0.1.0 pull request, not filed as a
second pull request.

## Checks before tagging

1. `tools/dev/check.sh lint` is clean; new and changed C++ is formatted with
   the repository's `.clang-format`.
2. `extension.json` validates, and `models.lock.json` passes Gufo's
   `tools/models/lock.py --check`. Every included Gufo header is public except
   the one listed in [HEADERS.md](HEADERS.md). No `getenv`, process launching,
   network, `execute_process`, `FetchContent`, prebuilt binary or private Gufo
   header in the shipped sources (the lint enforces the patterns). The one
   environment read in the build is at configure time:
   `src/muse_glimmer/tokenizer-rs/CMakeLists.txt` reads `CARGO_HOME` (falling
   back to `HOME`/.cargo) and `CARGO_SOURCE_CRATES_IO_REPLACE_WITH` to find the
   Cargo configuration and check that the locked crates were fetched. C++
   `getenv` appears only in tests.
3. No CPU provider and no CPU-served model id in the manifest. CPU code
   (`reference.cpp`, the vision reference) is linked only into test targets.
4. Scrub the tree **and the history** for host names, home paths, notes
   paths and personal names. If any commit names them, publish from a fresh
   single-commit history (`git checkout --orphan`, one commit, same tree) and tag
   that commit; keep the working history private.
5. Test the artifact that is distributed: from the tagged public commit,
   `gufo extension install <repo URL>@<commit>` into an empty store and an empty
   HOME with no GPU visible, after the explicit Cargo fetch step; a fresh empty
   `CARGO_HOME` must stop at configure with the fetch message. Check provider
   discovery (`gufo diagnose --section extensions`) and that the licences are in
   the installed tree. An in-tree build is not this check.
6. Catalogue fields: `base_model` `Muse-Glimmer 30B` (a model name, as the
   registry's other entries use), `quantization` `["BF16"]` (the schema needs
   at least one entry; BF16 as published), `drafting` `[]`, `image_input` true
   only if V1 to V3 passed on the device (as written, or restated with the
   numbers disclosed), otherwise false with the build text-only
   ([RECIPES.md](RECIPES.md), "Text-only build").

## Filing

GitHub writes use the authenticated `gh` CLI as the repository owner: run
`gh api user --jq .login` before every write and require the owner's login;
verify the author afterwards. A connected app is not a fallback.

1. Tag `v<version>` on the exact commit (and, for the first release, make the
   repository public). Never move or delete a published tag.
2. From a fresh clean clone of that commit compute the digest with the
   registry's `tools/registry.py digest` (untracked files change it).
3. Add `extensions/muse_glimmer.json`: name, repository URL, licence expression
   `MIT AND Apache-2.0 AND BSD-3-Clause` (own code MIT; adapted files Apache-2.0;
   PyTorch reduction order BSD-3), maintainer, version equal to `extension.json`,
   the full commit, the digest, API floor `>= 0.3.76`, platform `linux`, and the
   four catalogue fields above.
4. `tools/registry.py index`, then `check`, then `verify muse_glimmer`.
5. Open one pull request from the fork with the registry template filled in:
   the exact release, licences, model source and licence, evidence with the kit
   output directories, what was not run, and any dependency on a host change
   (none is known). First line: the status that gates merging, when there is one.
6. Never edit a merged release. A fix is a new commit, version and release;
   recompute the digest after the last change.

A registry pull request is a submission, not an accepted entry.
