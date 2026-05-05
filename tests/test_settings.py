from legal_rag.settings import AppSettings


def test_settings_resolve_relative_paths():
    settings = AppSettings()
    resolved = settings.resolve_path("./data")
    assert resolved.is_absolute()

