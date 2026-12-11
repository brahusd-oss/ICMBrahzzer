import time

import pytest

tk = pytest.importorskip("tkinter")


def test_app_builds_and_calculates():
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display available")
    root.withdraw()
    from icmbrahzzer.ui.tk_app import App

    app = App(root)
    app.calculate()
    for _ in range(200):
        root.update()
        if app.analysis is not None:
            break
        time.sleep(0.05)
    assert app.analysis is not None
    assert app.analysis.ev.sum() == pytest.approx(app.t.remaining_pool)
    # typing stacks with names, k/m and bb suffixes
    app._set_text(app.tx_stacks, "Hero 1.2m\n850k\n25bb\n2000000")
    app.on_setup_changed()
    assert [p.stack for p in app.t.table] == [1_200_000, 850_000, 25 * app.t.bb, 2_000_000]
    assert app.t.table[0].name == "Hero"
    root.destroy()
