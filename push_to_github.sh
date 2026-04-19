#!/usr/bin/env bash
# ----------------------------------------------------------------------------
# ted-detection -> GitHub (atabaymd/ted-detection) tek-komut kurulum scripti
# Kullanım:
#   cd ~/Downloads/ted_detection
#   bash push_to_github.sh
# ----------------------------------------------------------------------------

set -e

GH_USER="atabaymd"
REPO_NAME="ted-detection"
VISIBILITY="public"            # public veya private
COMMIT_MSG="Initial commit: TED detection GUI & training pipeline"

cd "$(dirname "$0")"
echo ">> Çalışılan klasör: $(pwd)"

# 1) Varsa eski/bozuk .git klasörünü temizle
if [ -d ".git" ]; then
  echo ">> Eski .git klasörü bulundu, temizleniyor..."
  rm -rf .git
fi

# 2) Fresh git init
echo ">> git init (main branch)"
git init -b main

# 3) Kullanıcı ve email set (global ayar yoksa)
git config user.email "$(git config --global user.email 2>/dev/null || echo 'baytaroglua@gmail.com')"
git config user.name  "$(git config --global user.name  2>/dev/null || echo 'Ata Baytaroglu')"

# 4) Tüm dosyaları ekle (zaten .gitignore ile filtreli)
echo ">> git add -A"
git add -A

# 5) İlk commit
echo ">> git commit"
git commit -m "$COMMIT_MSG"

# 6) GitHub repo'sunu oluştur + push
if command -v gh >/dev/null 2>&1; then
  echo ">> 'gh' CLI bulundu. GitHub auth kontrol ediliyor..."
  if ! gh auth status >/dev/null 2>&1; then
    echo ">> 'gh' oturum açık değil. Şimdi giriş yapalım:"
    gh auth login
  fi

  echo ">> GitHub repo oluşturuluyor: $GH_USER/$REPO_NAME ($VISIBILITY) ve push ediliyor..."
  gh repo create "$GH_USER/$REPO_NAME" --"$VISIBILITY" --source=. --remote=origin --push

  echo ""
  echo "✅ Tamamlandı! Repo: https://github.com/$GH_USER/$REPO_NAME"
else
  echo ""
  echo "⚠️  'gh' CLI kurulu değil. İki seçeneğiniz var:"
  echo ""
  echo "A) 'gh' yükleyin (Homebrew ile):"
  echo "     brew install gh && gh auth login && bash push_to_github.sh"
  echo ""
  echo "B) Repoyu tarayıcıdan manuel açıp push komutlarını çalıştırın:"
  echo "     1. https://github.com/new adresine gidin"
  echo "        - Repository name: $REPO_NAME"
  echo "        - Owner: $GH_USER"
  echo "        - Visibility: $VISIBILITY"
  echo "        - README/.gitignore/license EKLEMEYİN (boş bırakın)"
  echo "     2. Sonra bu komutları çalıştırın:"
  echo "        git remote add origin https://github.com/$GH_USER/$REPO_NAME.git"
  echo "        git branch -M main"
  echo "        git push -u origin main"
  echo ""
  exit 0
fi
