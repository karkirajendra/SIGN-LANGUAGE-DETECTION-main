from django.contrib.auth import views as auth_views
from django.urls import path

from recognition import views

urlpatterns = [
    path("login/", auth_views.LoginView.as_view(template_name="recognition/login.html"), name="login"),
    path("logout/", auth_views.LogoutView.as_view(), name="logout"),
    path("", views.dashboard, name="dashboard"),
    path("collect/", views.collect, name="collect"),
    path("live/", views.live, name="live"),
    path("train/", views.train, name="train"),
    path("evaluate/", views.evaluate, name="evaluate"),
    path("cross-validation/", views.cross_validation, name="cross_validation"),
    path("jobs/<int:pk>/", views.job_detail, name="job_detail"),
    path("jobs/start/<str:kind>/", views.start_job, name="start_job"),
    path("dataset/", views.dataset, name="dataset"),
    path("dataset/delete/", views.delete_sign, name="delete_sign"),
    path("dataset/add/", views.add_sign, name="add_sign"),
    path("review/", views.review, name="review"),
    path("review/frame/", views.review_frame, name="review_frame"),
    path("review/delete/", views.delete_recording, name="delete_recording"),
    path("golden-ratio/", views.golden_ratio, name="golden_ratio"),
    path("settings/", views.settings_page, name="settings"),
    path("api/record/", views.api_record, name="api_record"),
    path("api/live/frame/", views.api_live_frame, name="api_live_frame"),
    path("api/live/stop/", views.api_live_stop, name="api_live_stop"),
    path("api/jobs/<int:pk>/", views.api_job, name="api_job"),
]
