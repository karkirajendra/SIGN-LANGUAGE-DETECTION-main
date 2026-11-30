"""Tests for the Django app. They use stubs for the camera, the model and background jobs,
so they run quickly and never start real training. Run from django_app/:  ../venv/bin/python manage.py test"""

from unittest import mock

import cv2
import numpy as np
from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.urls import reverse

from recognition import services
from signlang.config import NUM_FEATURES

PAGES = ["dashboard", "collect", "live", "train", "evaluate", "cross_validation", "dataset", "settings"]


def _jpeg():
    frame = np.zeros((48, 64, 3), np.uint8)
    return cv2.imencode(".jpg", frame)[1].tobytes()


def _upload(blob, name="frame.jpg"):
    return SimpleUploadedFile(name, blob, content_type="image/jpeg")


def _hands_clip(length=30):
    clip = np.zeros((length, NUM_FEATURES), np.float32)
    clip[:, :132] = 0.5
    clip[:, 132:195] = 0.3
    return clip


class PagesTest(TestCase):
    def setUp(self):
        User = get_user_model()
        self.user = User.objects.create_user("learner", password="pw-learner-123")
        self.staff = User.objects.create_user("teacher", password="pw-teacher-123", is_staff=True)

    def test_pages_redirect_to_login_when_signed_out(self):
        for name in PAGES:
            response = self.client.get(reverse(name))
            self.assertEqual(response.status_code, 302, name)
            self.assertIn("/login/", response["Location"], name)

    def test_pages_load_for_a_signed_in_user(self):
        self.client.force_login(self.user)
        for name in PAGES:
            response = self.client.get(reverse(name))
            self.assertEqual(response.status_code, 200, name)

    def test_login_page_is_public(self):
        self.assertEqual(self.client.get(reverse("login")).status_code, 200)


class StaffOnlyTest(TestCase):
    def setUp(self):
        User = get_user_model()
        self.user = User.objects.create_user("learner", password="pw-learner-123")
        self.staff = User.objects.create_user("teacher", password="pw-teacher-123", is_staff=True)

    def test_non_staff_cannot_start_training(self):
        self.client.force_login(self.user)
        with mock.patch.object(services, "start_job") as start:
            response = self.client.post(reverse("start_job", args=["train"]))
        self.assertEqual(response.status_code, 403)
        start.assert_not_called()

    def test_staff_can_start_training_and_is_sent_to_the_job(self):
        self.client.force_login(self.staff)
        fake_job = mock.Mock(pk=7)
        ready = {"ready": True, "needed": 9, "short": [], "rows": [], "have": {}}
        with (
            mock.patch.object(services, "training_readiness", return_value=ready),
            mock.patch.object(services, "start_job", return_value=fake_job) as start,
        ):
            response = self.client.post(reverse("start_job", args=["train"]))
        start.assert_called_once()
        self.assertRedirects(response, reverse("job_detail", args=[7]), fetch_redirect_response=False)

    def test_second_job_is_refused_while_one_runs(self):
        self.client.force_login(self.staff)
        with mock.patch.object(services, "start_job", side_effect=RuntimeError("busy")):
            response = self.client.post(reverse("start_job", args=["cv"]))
        self.assertEqual(response.status_code, 409)
        self.assertContains(response, "busy", status_code=409)

    def test_non_staff_cannot_delete_data(self):
        self.client.force_login(self.user)
        with mock.patch.object(services, "delete_sign") as delete:
            response = self.client.post(reverse("delete_sign"), {"sign": "yes", "confirm": "yes"})
        self.assertEqual(response.status_code, 403)
        delete.assert_not_called()

    def test_delete_needs_confirmation(self):
        self.client.force_login(self.staff)
        with mock.patch.object(services, "delete_sign") as delete:
            self.client.post(reverse("delete_sign"), {"sign": "yes"})
        delete.assert_not_called()


@override_settings(ROOT_URLCONF="signdjango.urls")
class RecordingTest(TestCase):
    def setUp(self):
        User = get_user_model()
        self.user = User.objects.create_user("learner", password="pw-learner-123")
        self.client.force_login(self.user)

    def test_recording_with_hands_is_saved(self):
        from signlang import storage

        with mock.patch.object(services, "features_from_jpegs", return_value=_hands_clip()), mock.patch.object(
            storage, "DATABASE_URL", ""
        ), mock.patch.object(storage, "DATA_PATH", self._tmp()):
            response = self.client.post(
                reverse("api_record"),
                {"sign": services.sign_names()[0], "frame": [_upload(_jpeg()) for _ in range(30)]},
            )
        data = response.json()
        self.assertTrue(data["saved"], data)
        self.assertIn("Saved video", data["message"])

    def test_recording_without_hands_is_not_saved(self):
        from signlang import storage

        empty = np.zeros((30, NUM_FEATURES), np.float32)
        with mock.patch.object(services, "features_from_jpegs", return_value=empty), mock.patch.object(
            storage, "DATABASE_URL", ""
        ), mock.patch.object(storage, "DATA_PATH", self._tmp()):
            response = self.client.post(
                reverse("api_record"),
                {"sign": services.sign_names()[0], "frame": [_upload(_jpeg()) for _ in range(30)]},
            )
        data = response.json()
        self.assertFalse(data["saved"])
        self.assertIn("Not saved", data["message"])

    def test_recording_without_frames_is_an_error(self):
        response = self.client.post(reverse("api_record"), {"sign": services.sign_names()[0]})
        self.assertEqual(response.status_code, 400)

    def _tmp(self):
        import tempfile

        return tempfile.mkdtemp()


class LiveTest(TestCase):
    def setUp(self):
        User = get_user_model()
        self.user = User.objects.create_user("learner", password="pw-learner-123")
        self.client.force_login(self.user)

    def test_live_frame_without_a_model_explains_what_to_do(self):
        with mock.patch.object(services, "MODEL_NAME", "/nonexistent/sign1.keras"):
            services._model_cache.update(key=None, model=None)
            response = self.client.post(reverse("api_live_frame"), {"frame": _upload(_jpeg())})
        self.assertEqual(response.status_code, 409)
        self.assertIn("No trained model", response.json()["error"])


class JobTest(TestCase):
    def setUp(self):
        User = get_user_model()
        self.user = User.objects.create_user("learner", password="pw-learner-123")
        self.client.force_login(self.user)

    def test_job_api_reports_status_and_log(self):
        import tempfile
        from pathlib import Path

        from recognition.models import Job

        log = Path(tempfile.mkdtemp()) / "job.log"
        log.write_text("line one\nline two\n", encoding="utf-8")
        job = Job.objects.create(kind="train", command="signlang train", status="finished", exit_code=0, log_path=str(log))
        response = self.client.get(reverse("api_job", args=[job.pk]))
        data = response.json()
        self.assertEqual(data["status"], "finished")
        self.assertIn("line two", data["log"])
