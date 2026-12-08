import csv
import pytest

def test_keyboard_relocation_and_export(monkeypatch,tmp_path):
    monkeypatch.setenv("SDL_VIDEODRIVER","dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER","dummy")
    pygame=pytest.importorskip("pygame")
    from ui import app
    monkeypatch.chdir(tmp_path)
    batches=iter([[pygame.event.Event(pygame.KEYDOWN,key=pygame.K_SPACE),
                   pygame.event.Event(pygame.KEYDOWN,key=pygame.K_m),
                   pygame.event.Event(pygame.KEYDOWN,key=pygame.K_e)],
                  [pygame.event.Event(pygame.QUIT)]])
    monkeypatch.setattr(pygame.event,"get",lambda:next(batches))
    with pytest.raises(SystemExit):
        app.main()
    with next((tmp_path/"exports").glob("*.csv")).open() as f:
        rows=list(csv.DictReader(f))
    assert rows[-1]["phase"]=="1"
