from django.contrib import admin

from recognition.models import Job


@admin.register(Job)
class JobAdmin(admin.ModelAdmin):
    list_display = ("id", "kind", "status", "exit_code", "requested_by", "created_at", "finished_at")
    list_filter = ("kind", "status")
