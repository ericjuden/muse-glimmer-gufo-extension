# Releasing

The workflows below document releases through 0.4.0. For 0.5.0, use
the [current build](BUILD15.md), [review guide](REVIEW15.md) and
[serving regressions](STATUS.md#serving-regressions). The 0.5.0
[manifest](../extension.json) requires Gufo API `>= 0.3.111, < 0.3.118`.

Keep 0.5.0 in draft until Gufo [#2190](https://github.com/gufo-org/gufo/pull/2190)
and [#2191](https://github.com/gufo-org/gufo/pull/2191) land or equivalent
behavior is verified upstream. [#2195](https://github.com/gufo-org/gufo/pull/2195)
only affects benchmark setup. Before tagging, confirm the supported API
range on the merged host, install the exact candidate into a clean store,
and repeat the CLI and serving checks. Update the release target and
links to the final commit. Verify the registry digest against the tagged
source before submitting the registry update.

## Historical process

Adapted from the release notes of the author's other extensions
(`hy-memory-gufo-extension`, `unlimited-svg-gufo-extension`). A release is
proposed only after the exact source revision, the installed module and the
model checks have passed the gates in [QUALITY.md](QUALITY.md). Every number in
the README, QUALITY and the registry pull request traces to a file under
`docs/artifacts/` (JSON with a schema id, host paths scrubbed) or to a kit
output directory recorded in `docs/STATUS.md`.

Three releases, one extension, one registry pull request: **0.1.0** (text, and
image input only if V1 to V3 pass on the device), **0.2.0** (adds the
Jacobian lens; developed on a `lens` branch and merged with the 0.1.0 tree
after 0.1.0 was filed) and **0.3.0** (adds the quantized model with the DFlash
drafter and the K-quant projector; developed on the branch `q4-int`). The
public history is one commit per release: 0.1.0 is a single commit, 0.2.0 one
commit whose parent is the 0.1.0 commit, 0.3.0 one commit whose parent is the
public `v0.2.0` commit. Later releases are added to the branch of the 0.1.0
pull request, not filed as a new pull request.

### Release 0.3.0 as one commit on public v0.2.0

The tree of `q4-int` was built on the development commit whose tree equals the
public `v0.2.0` tree (`git rev-parse v0.2.0^{tree}` equals that commit's
tree), so the 0.3.0 tree is that tree plus the quantized model. After the
hardware unit has filled README, QUALITY and STATUS and the device gates are
read:

1. Rebase `q4-int` on the dev `main` if main moved; fast-forward dev `main`
   (never the public repository first).
2. `git fetch public --tags`; check `git rev-parse public/v0.2.0^{commit}` is
   the parent you expect.
3. Publish one commit: `git commit-tree <q4-int tree> -p <v0.2.0 commit> -F
   <message>`, author and committer the owner's noreply identity, the message
   plain and ending with the attribution trailer; push it to the public `main`
   (a fast-forward from `v0.2.0`), tag `v0.3.0` (annotated, with the notes), and
   verify with an unauthenticated `git ls-remote`.
4. `muse-q4-url-smoke` (kit, `max_s` 900): install by URL from the tagged
   commit into an empty store and HOME, then one drafted request.
5. Digest from a clean clone (`tools/registry.py digest`), add the 0.3.0
   release to `extensions/muse_glimmer.json` on the registry pull request's
   branch (update `description`, `quantization` to `["BF16", "UD-Q4_K_XL"]`,
   `drafting` to `["dflash2"]` only if D1 and D2 passed, `image_input` as
   measured), then `index`, `check`, `verify muse_glimmer`, push, and edit the
   pull request's title and body: the quantized model first, the measured
   undrafted and drafted tokens/s with acceptance, memory, the gates with
   numbers, and what was not run.

If the drafter fails D1 after one fix round, release without it (`drafting`
stays empty and the manifest's `speculative` entry and `--muse-dflash` stay as
a documented option that is off by default). If the lens filing is not yet
public when this is read, 0.3.0 carries the lens too (it is in the tree).

### Release 0.3.1 as one commit on public v0.3.0

0.3.1 adds the UD-Q6_K_XL model id and the Q8_0 one-row kernel fix (dev branch `q2/ladder`, which starts from the
tree of public `v0.3.0`). The steps are those of 0.3.0, with `v0.3.0` as the parent and these settings:

- The URL smoke step is `muse-q2-url-smoke` with `QUANT=q6`.
- The registry entry gets `quantization` `["BF16", "UD-Q4_K_XL", "UD-Q6_K_XL"]`.
- Make a fresh registry worktree from the fork head of the pull request branch. Never reuse an old one.
- Before pushing, `git log --format=%ae origin/main..HEAD` must show only the numeric noreply address.

### Release 0.4.0 as one commit on public v0.3.1

0.4.0 is everything of dev branch `q2-int` that passed on the device. It goes into the same registry pull request
(PR 92, fork branch `add-muse_glimmer-0.1.0`) as one public commit on the newest public tag, `v0.3.1`. Steps:

1. Fill README, QUALITY and STATUS from the kit output directories (every number traces to one); apply the flip
   rules of QUALITY (`kNarrowRowsDefault`, adaptive drafting) only as the rules say, in a commit on the dev branch;
   leave `--muse-prefill` at `exact`.
2. `git fetch public --tags`; the parent is the newest public tag (`v0.3.1` for 0.4.0). The tree is that branch's tree (`git rev-parse <branch>^{tree}`); check the version in
   `extension.json` is the release's.
3. Scrub the tree **and** the author identities: the dev history carries a personal-domain author address, so it is
   never published. Publish one commit: `git commit-tree <tree> -p <tag commit> -F <message>`, author and committer
   only the numeric noreply identity, the message plain with the attribution trailer. `git log --format=%ae` over
   the new commit must show only that identity. Push it to the public `main`, tag `v<version>` (annotated), check with
   an unauthenticated `git ls-remote`.
4. `muse-q2-url-smoke` (kit, `max_s` 900): install by URL from the tagged commit into an empty store and HOME, then
   one drafted request, for each model id that passed.
5. Digest from a clean clone (`tools/registry.py digest`), update `extensions/muse_glimmer.json` on the pull request
   branch (`quantization` `["BF16", ...]` with only the K-quant files that passed on the device, `drafting`
   `["dflash2"]`, `image_input` true), `index`, `check`, `verify muse_glimmer`.
6. **Registry worktree rule.** Make a fresh worktree from the fork head (`git fetch` the fork, then `git worktree add
   <dir> origin/add-muse_glimmer-0.1.0` under `${TMPDIR:-/tmp}`), never reuse an old one. Before pushing,
   `git log --format=%ae origin/main..HEAD` must show only the numeric noreply address. **Never push from the
   registry worktree of the earlier rounds** (the `registry-muse` one): its local history still has the 0.2.0 commit with a personal-domain
   author. Use `gh api user --jq .login` (must print the owner) before every write and verify the author after.
7. Edit the pull request title and body: the ladder table (measured cells filled), the new speeds beside the 0.3.0
   ones, both prefill routes with their parity numbers, and what was not run.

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
   registry's other entries use), `quantization` `["BF16"]` for 0.1.0 and 0.2.0
   and `["BF16", "UD-Q4_K_XL"]` for 0.3.0, `drafting` `[]` before 0.3.0 and
   `["dflash2"]` for 0.3.0 only if D1 and D2 passed (`tools/registry.py
   verify` requires every `speculative` id of the manifest in `drafting`, and
   the provider declares the host's id `dflash2`, docs/RUNNER.md; the method
   is DFlash), `image_input` true
   only if V1 to V3 passed on the device (as written, or restated with the
   numbers disclosed), otherwise false with the build text-only
   ([RECIPES.md](RECIPES.md), "Text-only build"); for the quantized model only
   if V-Q passed, else the notes say it is text-only.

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
   the full commit, the digest, the API range from the tagged manifest,
   platform `linux`, and the
   four catalogue fields above.
4. `tools/registry.py index`, then `check`, then `verify muse_glimmer`.
5. Open one pull request from the fork with the registry template filled in:
   the exact release, licences, model source and licence, evidence with the kit
   output directories, what was not run, and any dependency on a host change
   (none is known). First line: the status that gates merging, when there is one.
6. Never edit a merged release. A fix is a new commit, version and release;
   recompute the digest after the last change.

A registry pull request is a submission, not an accepted entry.
