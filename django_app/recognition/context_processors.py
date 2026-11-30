from recognition import services


def restart_notice(request):
    """Tells every page when the config lists different signs from the ones this server loaded."""
    return {"restart_pending": services.restart_pending()}
