"""Django settings for the sign language web app (the Django version of `signlang app`).

The recognition code, settings file and data all live in the `signlang` package one folder up.
Django keeps its own small database (users, background jobs) in db.sqlite3, separate from the sign data.

Environment variables:
  SIGNLANG_DJANGO_SECRET   secret key (set a long random value before sharing the app)
  SIGNLANG_DJANGO_DEBUG    "1" for development (default), "0" for production
  SIGNLANG_DJANGO_HOSTS    comma-separated allowed hosts (default: localhost,127.0.0.1)
"""

import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent  # django_app/
PROJECT_ROOT = BASE_DIR.parent  # the folder that contains the signlang package
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEBUG = os.getenv("SIGNLANG_DJANGO_DEBUG", "1") == "1"
SECRET_KEY = os.getenv("SIGNLANG_DJANGO_SECRET", "")
if not SECRET_KEY:
    if not DEBUG:
        # Refuse to start in production with the placeholder key: anyone could forge login sessions.
        raise RuntimeError("Set SIGNLANG_DJANGO_SECRET to a long random value when SIGNLANG_DJANGO_DEBUG=0.")
    SECRET_KEY = "dev-only-change-this-before-sharing"  # development only
ALLOWED_HOSTS = [h.strip() for h in os.getenv("SIGNLANG_DJANGO_HOSTS", "localhost,127.0.0.1").split(",") if h.strip()]

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "recognition",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "signdjango.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

WSGI_APPLICATION = "signdjango.wsgi.application"

DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": BASE_DIR / "db.sqlite3",
    }
}

AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator"},
    {"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator"},
    {"NAME": "django.contrib.auth.password_validation.CommonPasswordValidator"},
    {"NAME": "django.contrib.auth.password_validation.NumericPasswordValidator"},
]

LANGUAGE_CODE = "en-us"
TIME_ZONE = "UTC"
USE_I18N = True
USE_TZ = True

STATIC_URL = "static/"
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

LOGIN_URL = "login"
LOGIN_REDIRECT_URL = "dashboard"
LOGOUT_REDIRECT_URL = "login"

# Collect and live send several camera frames per request.
DATA_UPLOAD_MAX_MEMORY_SIZE = 20 * 1024 * 1024
FILE_UPLOAD_MAX_MEMORY_SIZE = 20 * 1024 * 1024
