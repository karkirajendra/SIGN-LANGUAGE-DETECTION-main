import functools

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.core.exceptions import PermissionDenied
from django.http import JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_GET, require_POST

from recognition import services
from recognition.models import Job


def staff_required(view):
    """Training, cross-validation, deleting data and the job log need a staff account."""

    @functools.wraps(view)
    @login_required
    def wrapper(request, *args, **kwargs):
        if not request.user.is_staff:
            raise PermissionDenied("Staff accounts only.")
        return view(request, *args, **kwargs)

    return wrapper


def _confusion_rows(run, names):
    matrix = run["confusion_matrix"]
    if len(matrix) != len(names) or any(len(row) != len(names) for row in matrix):
        return None  # trained on a different set of signs; the template hides the matrix
    top = max((max(row) for row in matrix), default=0) or 1
    return [
        {"actual": names[i], "cells": [{"n": matrix[i][j], "shade": round(matrix[i][j] / top, 2)} for j in range(len(names))]}
        for i in range(len(names))
    ]


@login_required
def dashboard(request):
    runs = services.training_runs()
    cv = services.cv_runs()
    latest = runs[0] if runs else None
    return render(
        request,
        "recognition/dashboard.html",
        {
            "model": services.model_status(),
            "counts": services.sign_counts(),
            "total": services.total_sequences(),
            "runs": runs[:8],
            "cv_runs": cv[:8],
            "latest": latest,
            "latest_matrix": _confusion_rows(latest, services.SIGN_NAMES) if latest else None,
            "names": services.SIGN_NAMES,
        },
    )


@login_required
def collect(request):
    return render(request, "recognition/collect.html", {"counts": services.sign_counts()})


@login_required
@require_POST
def api_record(request):
    """Receive the JPEG frames of one recorded sign and save it if the hands were visible enough."""
    sign = request.POST.get("sign", "")
    frames = request.FILES.getlist("frame")
    if not frames:
        return JsonResponse({"saved": False, "message": "No frames received."}, status=400)
    blobs = [f.read() for f in frames]
    try:
        features = services.features_from_jpegs(blobs)
        result = services.save_recording(sign, features)
    except ValueError as err:
        return JsonResponse({"saved": False, "message": str(err)}, status=400)
    return JsonResponse(result)


@login_required
def live(request):
    return render(request, "recognition/live.html", {"model": services.model_status(), "names": services.SIGN_NAMES})


def _session_key(request):
    if not request.session.session_key:
        request.session.save()
    return request.session.session_key


@login_required
@require_POST
def api_live_frame(request):
    frame = request.FILES.get("frame")
    if frame is None:
        return JsonResponse({"error": "No frame received."}, status=400)
    try:
        session = services.live_session(_session_key(request))
    except ValueError as err:  # no trained model yet
        return JsonResponse({"error": str(err)}, status=409)
    return JsonResponse(session.process(frame.read()))


@login_required
@require_POST
def api_live_stop(request):
    services.end_live_session(_session_key(request))
    return JsonResponse({"stopped": True})


@login_required
def train(request):
    return render(request, "recognition/jobs_start.html", _job_page_context(request, "train", "Train the model"))


@login_required
def evaluate(request):
    return render(request, "recognition/jobs_start.html", _job_page_context(request, "evaluate", "Evaluate the active model"))


@login_required
def cross_validation(request):
    return render(request, "recognition/jobs_start.html", _job_page_context(request, "cv", "Cross-validation"))


def _job_page_context(request, kind, title):
    return {
        "kind": kind,
        "title": title,
        "is_staff": request.user.is_staff,
        "jobs": Job.objects.filter(kind=kind)[:6],
        "running": services.running_job(),
        "runs": services.training_runs()[:6] if kind == "train" else [],
        "cv_runs": services.cv_runs()[:6] if kind == "cv" else [],
        "model": services.model_status(),
        "counts": services.sign_counts(),
        "readiness": services.training_readiness() if kind == "train" else None,
    }


@staff_required
@require_POST
def start_job(request, kind):
    commands = {"train": ["train"], "evaluate": ["evaluate"], "cv": ["cv"]}
    if kind not in commands:
        raise PermissionDenied("Unknown job.")
    if kind == "train" and not services.training_readiness()["ready"]:
        readiness = services.training_readiness()
        short = ", ".join(readiness["short"])
        error = f"Each sign needs at least {readiness['needed']} videos before training. Short: {short}."
        return render(
            request,
            "recognition/jobs_start.html",
            {**_job_page_context(request, kind, "Job"), "error": error},
            status=409,
        )
    try:
        job = services.start_job(kind, commands[kind], user=request.user)
    except RuntimeError as err:
        return render(
            request,
            "recognition/jobs_start.html",
            {**_job_page_context(request, kind, "Job"), "error": str(err)},
            status=409,
        )
    return redirect("job_detail", pk=job.pk)


@login_required
@require_GET
def job_detail(request, pk):
    job = get_object_or_404(Job, pk=pk)
    return render(request, "recognition/job_detail.html", {"job": job, "log": services.read_log(job)})


@login_required
@require_GET
def api_job(request, pk):
    job = get_object_or_404(Job, pk=pk)
    return JsonResponse({"status": job.status, "exit_code": job.exit_code, "log": services.read_log(job)})


@login_required
def dataset(request):
    return render(
        request,
        "recognition/dataset.html",
        {
            "counts": services.sign_counts(),
            "is_staff": request.user.is_staff,
            "min_videos": services.min_videos_after_adding_sign(),
        },
    )


@staff_required
@require_POST
def delete_sign(request):
    sign = request.POST.get("sign", "")
    if request.POST.get("confirm") != "yes":
        return redirect("dataset")
    services.delete_sign(sign)
    return redirect("dataset")


@staff_required
@require_POST
def add_sign(request):
    try:
        added = services.add_sign(request.POST.get("sign_name", ""))
    except (ValueError, OSError) as err:
        messages.error(request, str(err))
    else:
        messages.success(request, f"Added '{added}'. Restart the server to start recording it.")
    return redirect("dataset")


@login_required
def golden_ratio(request):
    context = {"result": None, "error": None}
    if request.method == "POST":
        photo = request.FILES.get("photo")
        if photo is None:
            context["error"] = "Choose a photo first."
        else:
            try:
                context["result"] = services.golden_ratio_for_photo(photo.read())
            except ValueError as err:
                context["error"] = str(err)
    return render(request, "recognition/golden_ratio.html", context)


@login_required
def settings_page(request):
    return render(request, "recognition/settings.html", {"rows": services.config_rows()})
