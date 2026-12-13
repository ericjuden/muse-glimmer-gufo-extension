# Sourced by the helper scripts in tools/dev. Defines where things live on the
# compute host. Override any of these from the environment; no value is a secret.
#   W   work root on the compute host (not /tmp: it is cleared at boot)
: "${W:?set W to the work root on the compute host, a directory under /var/tmp, say}"
: "${NAME:=muse-glimmer-gufo-extension}"
EXT=${EXT:-$W/$NAME}                  # staged source
B=${B:-$W/$NAME.build}                # build directory (a sibling: rsync --delete keeps it)
export MUSE_CARGO_HOME=${MUSE_CARGO_HOME:-$W/$NAME.cargo-home}
export SDK_ROOT=${SDK_ROOT:-$W/sdk}
LOCKS=${LOCKS:-$W/locks}
RUNTIME_TEST=${RUNTIME_TEST:-$HOME/.local/bin/runtime-test}
