"""
Django settings for the Christie RAG project.

Deliberately minimal: no database, no auth, no admin — this app has a
single global resource (the RAG pipeline) and no per-user persisted state.
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Dev-only key. Generate a real one before deploying anywhere public:
#   python -c "import secrets; print(secrets.token_urlsafe(50))"
SECRET_KEY = "dev-only-change-before-deploying-anywhere-public"

DEBUG = True

ALLOWED_HOSTS = ["localhost", "127.0.0.1"]

INSTALLED_APPS = [
    "django.contrib.staticfiles",
    "chat",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "christie_site.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [BASE_DIR / "templates"],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
            ],
        },
    },
]

WSGI_APPLICATION = "christie_site.wsgi.application"

# No models in this project — pipeline state lives in memory (chat/pipeline_singleton.py).
DATABASES = {}

STATIC_URL = "static/"
STATICFILES_DIRS = [BASE_DIR / "static"]

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

# The pipeline setup runs in a background thread and can take several
# minutes on first run (embedding 2,600+ chunks). Long request timeouts
# aren't needed since /api/ask/ streams — but /api/setup/ returns instantly
# and the frontend polls /api/status/ instead of blocking on one request.
