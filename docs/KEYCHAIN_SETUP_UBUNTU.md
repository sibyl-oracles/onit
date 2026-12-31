# Fixing the OS keychain on Ubuntu (Secret Service / GNOME Keyring)

OnIt stores your secrets (API keys, bot tokens) in your OS keychain — on
Linux, the Secret Service, provided by `gnome-keyring-daemon`. When that
backend is missing or broken, `onit setup --doctor` says **"No usable
keychain"** and offers to fall back to a plaintext file, which you almost
certainly do not want.

This guide walks through every failure mode we have actually hit on Ubuntu
(in our case Ubuntu on a shared multi-user box, over SSH, inside a
virtualenv), in the order you are likely to hit them. Every step ends with a
check, so you always know whether the problem is fixed before moving on.

## 0. Diagnose first

```bash
onit setup --doctor
```

Read the *keychain backend* and *Secret Service* lines:

- `backend module  keyring.backends.SecretService` + `Secret Service  reachable`
  but **store + read back FAILED** → your daemon works; the problem is in the
  Python `keyring` package. Go to **§3** (the most common cause).
- `Secret Service  unreachable` / no daemon → go to **§1–2**.
- Everything green except a plaintext-file warning → done, run `onit setup`.

A quick manual probe you can run at any point, with no OnIt involved:

```bash
python -c "import keyring; keyring.set_password('probe','probe','x'); print(keyring.get_password('probe','probe'))"
# expect: x    (and no traceback)
```

## 1. Check a daemon is running for *your* user

```bash
ps -ef | grep [g]nome-keyring-daemon
```

Look for a line owned by your username with `--components=secrets`. On a
multi-user machine other users will have their own daemons — ignore those.

If yours is missing, do **not** try this (it is a dead end; the daemon exits
silently when started this way on Ubuntu):

```bash
# BAD — do not use:
eval "$(printf 'unused\n' | gnome-keyring-daemon --login --daemonize --components=secrets)"
```

Instead, let systemd start it via the session bus:

```bash
systemctl --user start gnome-keyring-daemon.socket
```

Then trigger it and unlock the login collection:

```bash
printf 'unused\n' | gnome-keyring-daemon --unlock
```

**Check:**

```bash
ps -ef | grep [g]nome-keyring-daemon | grep "$(whoami)"
ls -la ~/.local/share/keyrings/        # login.keyring should exist (>100 B)
```

Note: `login.keyring` is created lazily — it appears only after the first
unlock/store, so an empty directory right after `--login` is normal, not a
failure.

## 2. Unlock the keyring

The collection must be unlocked or every store fails with
`Object does not exist at path /org/freedesktop/secrets/collection/login`.

```bash
printf 'unused\n' | gnome-keyring-daemon --unlock
```

(Any string works as the unlock password on a personal box; pick something
and reuse it.)

**Check:**

```bash
printf 'probe-value' | secret-tool store --label=onit-test service onit key testkey
secret-tool lookup service onit key testkey        # must print: probe-value
secret-tool clear service onit key testkey
```

If `secret-tool` is missing: `sudo apt install libsecret-tools`.

## 3. The real blocker most of the time: a stale keyring config file

If the daemon is up and `secret-tool` round-trips but the Python probe still
fails, get the actual traceback — OnIt's doctor summarizes it and can
mislead (it once blamed a missing `secretstorage` binding when the real
error was something else entirely):

```bash
python -c "import keyring; keyring.set_password('probe','probe','x'); print('ok')"
```

If the traceback ends in:

```
ModuleNotFoundError: No module named 'keyrings'
```

you have a stale `keyringrc.cfg` left over from an old setup that forces a
backend from the retired `keyrings.*` namespace (e.g. the plaintext-file
backend from `keyrings.alt`). The config is read **before** auto-detection,
so even a perfectly working Secret Service never gets considered.

Find it:

```bash
for f in ~/.config/python_keyring/keyringrc.cfg \
         ~/.python_keyring/keyringrc.cfg \
         /etc/python_keyring/keyringrc.cfg; do
  [ -f "$f" ] && echo "== $f" && cat "$f"
done
```

Fix it — repoint it at the backend your venv actually ships:

```bash
mkdir -p ~/.config/python_keyring
cat > ~/.config/python_keyring/keyringrc.cfg <<'EOF'
[backend]
default-keyring=keyring.backends.SecretService.Keyring
EOF
```

(If you found the file in one of the other two locations, edit it there
instead. Keep any other lines it had.)

**Check:**

```bash
python -c "import keyring; print(keyring.get_keyring())"
# expect: keyring.backends.SecretService.Keyring
python -c "import keyring; keyring.set_password('probe','probe','x'); print(keyring.get_password('probe','probe'), 'ok')"
```

## 4. Make sure the packages are installed in the right interpreter

OnIt runs inside a virtualenv. `pip` installs into the venv; `apt` installs
into the system Python, which the venv does not read. So:

```bash
pip install keyring secretstorage        # inside the venv — this is the one that matters
sudo apt install gnome-keyring           # system binary, apt is the only way
```

## 5. Run setup and migrate your secrets

```bash
onit setup --doctor     # expect: store + read back OK
onit setup              # offers to move secrets out of ~/.onit/secrets.yaml into the keychain
onit setup --show       # secret tails should now be tagged (keychain), not (env)
```

## 6. Durability — what happens after a reboot

The daemon we started above serves your session but does not survive a
reboot, and the keyring locks again. After a reboot:

```bash
printf 'unused\n' | gnome-keyring-daemon --unlock
```

For the permanent fix, let PAM unlock the keyring at login with your account
password:

```bash
sudo apt install libpam-gnome-keyring
rm -f ~/.local/share/keyrings/login.keyring    # drop the keyring minted with the throwaway password
# then log out and back in; PAM recreates login.keyring with your login password
```

Afterwards re-run `onit setup` to repopulate the secrets it held.

## Quick reference — the whole procedure on one screen

```bash
# 1. daemon + unlock
systemctl --user start gnome-keyring-daemon.socket
printf 'unused\n' | gnome-keyring-daemon --unlock

# 2. point the keyring package at Secret Service (fixes ModuleNotFoundError 'keyrings')
mkdir -p ~/.config/python_keyring
printf '[backend]\ndefault-keyring=keyring.backends.SecretService.Keyring\n' \
  > ~/.config/python_keyring/keyringrc.cfg

# 3. verify
python -c "import keyring; print(keyring.get_keyring())"
onit setup --doctor && onit setup
```

## Headless boxes (SSH, containers, CI) without systemd user units

If there is no user bus or systemd user session, start a private bus and a
keyring inside it, all in one command, and run setup inside that session:

```bash
export KEYRING_PASSWORD='pick-a-password'
dbus-run-session -- bash -c 'eval "$(echo -n "$KEYRING_PASSWORD" | gnome-keyring-daemon --start --unlock --components=secrets)" && onit setup'
```

Note that `--start` alone leaves the collection locked, which reads as "no
keychain"; the `--unlock` is what matters.
