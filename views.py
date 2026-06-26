"""
views.py
--------
Thin HTTP layer over ChristiePipeline. No business logic lives here —
everything delegates to pipeline_singleton / rag_pipeline.

Endpoints:
    GET  /                  index page
    GET  /api/status/       {status, error, stats}
    POST /api/setup/        kicks off background setup, returns immediately
    GET  /api/books/        list of indexed book titles (once ready)
    POST /api/ask/          streams the answer as plain text, then a JSON
                             sources payload after a delimiter
"""

import json

from django.http import (
    JsonResponse, StreamingHttpResponse, HttpResponseBadRequest,
)
from django.shortcuts import render
from django.views.decorators.http import require_GET, require_POST

from . import pipeline_singleton as ps

# Marks the boundary between streamed answer text and the trailing JSON
# sources payload. Chosen to be extremely unlikely to appear in prose.
SOURCE_DELIMITER = "\n@@@SOURCES@@@\n"


def index(request):
    return render(request, "chat/index.html")


@require_GET
def status(request):
    state = ps.get_state()
    payload = {"status": state["status"], "error": state["error"]}

    if state["status"] == "ready":
        payload["stats"] = state["pipeline"].stats()

    return JsonResponse(payload)


@require_POST
def setup(request):
    force_rebuild = request.POST.get("force_rebuild") == "true"
    ps.start_setup(force_rebuild=force_rebuild)
    return JsonResponse({"status": "starting"})


@require_GET
def books(request):
    state = ps.get_state()
    if state["status"] != "ready":
        return JsonResponse({"books": []})
    return JsonResponse({"books": state["pipeline"].books()})


@require_POST
def ask(request):
    state = ps.get_state()
    if state["status"] != "ready":
        return JsonResponse(
            {"error": "Pipeline not ready yet."}, status=409
        )

    try:
        data = json.loads(request.body or "{}")
    except json.JSONDecodeError:
        return HttpResponseBadRequest("Invalid JSON body.")

    question = (data.get("question") or "").strip()
    if not question:
        return HttpResponseBadRequest("'question' is required.")

    try:
        k = int(data.get("k") or 5)
    except (TypeError, ValueError):
        return HttpResponseBadRequest("'k' must be an integer.")

    book_filter   = data.get("book_filter") or None
    series_filter = data.get("series_filter") or None

    def _parse_year(value):
        if value in (None, ""):
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    year_from = _parse_year(data.get("year_from"))
    year_to   = _parse_year(data.get("year_to"))

    pipeline = state["pipeline"]

    def event_stream():
        sources = []
        for item in pipeline.stream(
            question, k=k,
            book_filter=book_filter,
            series_filter=series_filter,
            year_from=year_from,
            year_to=year_to,
        ):
            if isinstance(item, list):
                sources = item
            else:
                yield item

        sources_payload = [
            {
                "book":    s.book_title,
                "chapter": s.chapter_title,
                "score":   s.score,
            }
            for s in sources
        ]
        yield SOURCE_DELIMITER + json.dumps(sources_payload)

    response = StreamingHttpResponse(event_stream(), content_type="text/plain")
    # Prevent any intermediary (dev server, proxies) from buffering the stream
    response["Cache-Control"] = "no-cache"
    response["X-Accel-Buffering"] = "no"
    return response
