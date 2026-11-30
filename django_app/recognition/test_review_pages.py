"""Tests for the recording review pages. Uses a temporary data folder, so real recordings are never touched.
Run from django_app/:  ../venv/bin/python manage.py test recognition.test_review_pages
"""

import tempfile
from unittest import mock

import numpy as np
from django.contrib.auth import get_user_model
from django.test import TestCase
from django.urls import reverse

from recognition import services
from signlang import storage
from signlang.config import NUM_FEATURES


class ReviewPagesTest(TestCase):
    def setUp(self):
        User = get_user_model()
        self.learner = User.objects.create_user("learner", password="pw-learner-123")
        self.staff = User.objects.create_user("teacher", password="pw-teacher-123", is_staff=True)
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.patches = [
            mock.patch.object(storage, "DATA_PATH", self._tmp.name),
            mock.patch.object(storage, "DATABASE_URL", ""),
            mock.patch.object(services, "sign_names", return_value=["alpha", "beta"]),
        ]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)
        rng = np.random.default_rng(0)
        for n in range(3):
            storage.save_sequence("alpha", n, rng.random((4, NUM_FEATURES)).astype(np.float32))

    def test_pages_need_sign_in(self):
        self.assertEqual(self.client.get(reverse("review")).status_code, 302)

    def test_review_page_shows_recordings_and_frame_picture(self):
        self.client.force_login(self.learner)
        response = self.client.get(reverse("review"), {"sign": "alpha", "seq": 1})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Recording 1")
        self.assertContains(response, "/review/frame/?sign=alpha&amp;seq=1&amp;frame=0")

    def test_frame_picture_is_png(self):
        self.client.force_login(self.learner)
        response = self.client.get(reverse("review_frame"), {"sign": "alpha", "seq": 0, "frame": 2})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response["Content-Type"], "image/png")
        self.assertTrue(response.content.startswith(b"\x89PNG"))

    def test_frame_out_of_range_is_404(self):
        self.client.force_login(self.learner)
        response = self.client.get(reverse("review_frame"), {"sign": "alpha", "seq": 0, "frame": 99})
        self.assertEqual(response.status_code, 404)

    def test_learner_cannot_delete(self):
        self.client.force_login(self.learner)
        response = self.client.post(reverse("delete_recording"), {"sign": "alpha", "seq": 0})
        self.assertEqual(response.status_code, 403)
        self.assertEqual(storage.list_sequences("alpha"), [0, 1, 2])

    def test_staff_delete_renumbers(self):
        self.client.force_login(self.staff)
        self.client.post(reverse("delete_recording"), {"sign": "alpha", "seq": 0}, follow=True)
        self.assertEqual(storage.list_sequences("alpha"), [0, 1])
