"""Tests for the golden ratio page and adding a sign in the Django app. Run from django_app/:
../venv/bin/python manage.py test recognition.test_features
"""

from unittest import mock

import cv2
import numpy as np
from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase
from django.urls import reverse

from recognition import services


def _blank_jpeg():
    return cv2.imencode(".jpg", np.full((120, 160, 3), 128, np.uint8))[1].tobytes()


class GoldenRatioPageTest(TestCase):
    def setUp(self):
        self.user = get_user_model().objects.create_user("learner", password="pw-learner-123")

    def test_requires_sign_in(self):
        response = self.client.get(reverse("golden_ratio"))
        self.assertEqual(response.status_code, 302)
        self.assertIn("/login/", response["Location"])

    def test_page_loads_for_signed_in_user(self):
        self.client.force_login(self.user)
        response = self.client.get(reverse("golden_ratio"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'capture="user"')

    def test_post_without_photo_shows_error(self):
        self.client.force_login(self.user)
        response = self.client.post(reverse("golden_ratio"), {})
        self.assertContains(response, "Choose a photo first.")

    def test_unreadable_file_shows_error(self):
        self.client.force_login(self.user)
        photo = SimpleUploadedFile("photo.jpg", b"not an image", content_type="image/jpeg")
        response = self.client.post(reverse("golden_ratio"), {"photo": photo})
        self.assertContains(response, "Could not read this image.")

    def test_photo_without_a_face_shows_error(self):
        self.client.force_login(self.user)
        photo = SimpleUploadedFile("blank.jpg", _blank_jpeg(), content_type="image/jpeg")
        response = self.client.post(reverse("golden_ratio"), {"photo": photo})
        self.assertContains(response, "No face found.")

    def test_result_is_rendered(self):
        self.client.force_login(self.user)
        fake = {
            "score": 88,
            "category": "Close to the golden ratio",
            "level": "ok",
            "warnings": [],
            "phi": 1.62,
            "measures": [{"name": "Face height : face width", "value": 1.6, "closeness": 95}],
            "photo": "data:image/jpeg;base64,AAAA",
        }
        photo = SimpleUploadedFile("face.jpg", _blank_jpeg(), content_type="image/jpeg")
        with mock.patch.object(services, "golden_ratio_for_photo", return_value=fake):
            response = self.client.post(reverse("golden_ratio"), {"photo": photo})
        self.assertContains(response, "88 / 100")
        self.assertContains(response, "Face height : face width")


class AddSignTest(TestCase):
    def setUp(self):
        User = get_user_model()
        self.learner = User.objects.create_user("learner", password="pw-learner-123")
        self.staff = User.objects.create_user("teacher", password="pw-teacher-123", is_staff=True)

    def test_learner_cannot_add_a_sign(self):
        self.client.force_login(self.learner)
        with mock.patch.object(services, "add_sign") as add:
            response = self.client.post(reverse("add_sign"), {"sign_name": "thanks"})
        self.assertEqual(response.status_code, 403)
        add.assert_not_called()

    def test_staff_can_add_a_sign(self):
        self.client.force_login(self.staff)
        with mock.patch.object(services, "add_sign", return_value="thanks") as add:
            response = self.client.post(reverse("add_sign"), {"sign_name": "thanks"}, follow=True)
        add.assert_called_once_with("thanks")
        self.assertContains(response, "Added &#x27;thanks&#x27;")

    def test_invalid_name_shows_error(self):
        self.client.force_login(self.staff)
        with mock.patch.object(services, "add_sign", side_effect=ValueError("Use letters only.")):
            response = self.client.post(reverse("add_sign"), {"sign_name": "bad name"}, follow=True)
        self.assertContains(response, "Use letters only.")

    def test_form_only_shown_to_staff(self):
        self.client.force_login(self.learner)
        self.assertNotContains(self.client.get(reverse("dataset")), "Add a sign")
        self.client.force_login(self.staff)
        self.assertContains(self.client.get(reverse("dataset")), "Add a sign")


class TrainingReadinessTest(TestCase):
    def setUp(self):
        User = get_user_model()
        self.staff = User.objects.create_user("teacher", password="pw-teacher-123", is_staff=True)

    def test_start_is_refused_when_videos_are_short(self):
        self.client.force_login(self.staff)
        short = {"ready": False, "needed": 9, "short": ["thanks"], "rows": [], "have": {}}
        with (
            mock.patch.object(services, "training_readiness", return_value=short),
            mock.patch.object(services, "start_job") as start,
        ):
            response = self.client.post(reverse("start_job", args=["train"]))
        self.assertEqual(response.status_code, 409)
        self.assertContains(response, "Each sign needs at least 9 videos", status_code=409)
        start.assert_not_called()

    def test_new_sign_appears_without_restart(self):
        import os
        import tempfile
        from pathlib import Path

        import signlang.config as config

        self.client.force_login(self.staff)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ):
            os.environ.pop("SIGNS", None)
            path = Path(tmp) / "config.yaml"
            path.write_text('signs: ["please", "yes", "hello"]\n', encoding="utf-8")
            with mock.patch.object(config, "CONFIG_FILE", str(path)):
                self.assertEqual(services.sign_names(), ["please", "yes", "hello"])
                response = self.client.get(reverse("dataset"))
        self.assertContains(response, "<strong>hello</strong>")


class ProductionSecretTest(TestCase):
    def test_settings_refuse_placeholder_secret_when_debug_is_off(self):
        import os
        import subprocess
        import sys

        django_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env = {**os.environ, "SIGNLANG_DJANGO_DEBUG": "0"}
        env.pop("SIGNLANG_DJANGO_SECRET", None)
        result = subprocess.run(
            [sys.executable, "-c", "import signdjango.settings"],
            cwd=django_dir,
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("SIGNLANG_DJANGO_SECRET", result.stderr)
