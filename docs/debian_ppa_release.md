# Debian Packaging & Launchpad PPA Release Guide

This guide documents how to build, test, sign, and upload the `astro-stacker` Debian/Ubuntu package (installing `/usr/bin/astro_stacker` and `man astro_stacker`) using the helper scripts in `scripts/`.

---

## Prerequisites

Install the Debian packaging and upload tools:

```bash
sudo apt update
sudo apt install -y \
  build-essential cmake pkg-config libraw-dev \
  debhelper dpkg-dev devscripts dput lintian man-db
```

Ensure `gpg-agent` can prompt for your passphrase in the terminal (add `export GPG_TTY=$(tty)` to `~/.bashrc` to persist it):

```bash
chmod 700 ~/.gnupg
export GPG_TTY=$(tty)
```

---

## 1. Local Binary `.deb` Build & Smoke Test

Use [`scripts/build_deb.sh`](../scripts/build_deb.sh) to build the `.deb`, run `lintian`, and optionally install and smoke-test the binary and man page:

```bash
# Build and lint only
./scripts/build_deb.sh

# Build, lint, install via apt, run CLI/man checks, then remove
./scripts/build_deb.sh --install-test

# Include an end-to-end stacking smoke test on real .CR2 frames
./scripts/build_deb.sh --install-test \
  --lights /path/to/lights \
  --darks /path/to/darks
```

Run `./scripts/build_deb.sh --help` for all options (`--out-dir`, `--profile`, `--skip-lint`, `--keep-installed`).

---

## 2. One-Time Launchpad PPA & GPG Setup

Launchpad builds `.deb` binaries on its own buildds from **GPG-signed source packages**.

1. **Create a PPA** at https://launchpad.net (`https://launchpad.net/~<lp-username>` → **Create a new PPA**, e.g. slug `astro-stacker`).
2. **Generate a GPG key** matching the maintainer name/email in [`debian/changelog`](../debian/changelog):
   ```bash
   gpg --full-generate-key
   gpg --list-secret-keys --keyid-format=long
   ```
3. **Publish your public key** to Ubuntu's keyserver and import its 40-character fingerprint into Launchpad (**OpenPGP keys** on your profile):
   ```bash
   gpg --keyserver keyserver.ubuntu.com --send-keys <40-CHAR-FINGERPRINT>
   ```
4. **Confirm ownership** by saving the PGP-encrypted Launchpad confirmation email to `/tmp/lp_msg.asc` and decrypting it:
   ```bash
   export GPG_TTY=$(tty)
   gpg --decrypt /tmp/lp_msg.asc && rm /tmp/lp_msg.asc
   ```
   Open the decrypted confirmation URL in your browser.

---

## 3. Build & Upload Source Package(s) to Launchpad PPA

Make sure your packaging changes are committed to git first (`git archive` archives committed state).

Use [`scripts/upload_ppa.sh`](../scripts/upload_ppa.sh) to stage a clean `.orig.tar.gz` (excluding `debian/`, 95 MB `paper/`, and `legacy_2020/`), sign the source package(s) with GPG, and upload via `dput`:

```bash
# Dry-run unsigned test (verifies tarball + source package build without uploading)
./scripts/upload_ppa.sh --series noble,resolute --unsigned

# Upload for both Ubuntu 24.04 (noble) and Ubuntu 26.04 (resolute)
./scripts/upload_ppa.sh \
  --lp-user <your-lp-username> \
  --ppa astro-stacker \
  --series noble,resolute

# Or upload the exact version and series in debian/changelog
./scripts/upload_ppa.sh --lp-user <your-lp-username> --ppa astro-stacker
```

Optional flags (`./scripts/upload_ppa.sh --help`):
- `--gpg-key <fingerprint>` — specify your GPG key ID/fingerprint (required when `debian/changelog` uses a GitHub noreply email that differs from your GPG key's email)
- `--ppa-rev <N>` — bump the PPA suffix (`~ppa2~<series>1`) when re-uploading the same upstream version
- `--orig-mode auto|sa|sd` — control whether `.orig.tar.gz` is included (`auto` passes `-sa` for the first series and `-sd` for subsequent ones; use `sd` if the `.orig.tar.gz` is already uploaded to Launchpad)
- `--ref <git-ref>` — archive a specific git tag or commit instead of `HEAD`
- `--dry-run` — build and GPG-sign without calling `dput`

Watch the acceptance email and build status at:
`https://launchpad.net/~<your-lp-username>/+archive/ubuntu/<ppa-name>/+packages`

---

## 4. Test Installing From the PPA

Once Launchpad finishes building and publishing (typically 5–15 minutes):

```bash
sudo add-apt-repository ppa:<your-lp-username>/<ppa-name>
sudo apt update
sudo apt install astro-stacker
astro_stacker --version
man astro_stacker
```

---

## 5. Checklist for Future Releases

When bumping the version (e.g. `1.0.0` → `1.1.0`):

1. Update version in:
   - `CMakeLists.txt` (`project(astro_stacker VERSION ...)`)
   - `cpp_stacker/src/main.cpp` (`APP_VERSION`)
   - `docs/astro_stacker.1` (`.TH` header)
2. Add a new entry to `debian/changelog`:
   ```bash
   dch -v "1.1.0-1" -D noble "New upstream release 1.1.0."
   ```
3. Commit and tag the release (`git tag v1.1.0 && git push --tags`).
4. Run `./scripts/upload_ppa.sh --lp-user <your-lp-username> --series noble,resolute --ref v1.1.0`.
