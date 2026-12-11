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


def test_solver_tab_solves_and_locks():
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display available")
    root.withdraw()
    from icmbrahzzer.core.tournament import Player, Tournament
    from icmbrahzzer.solver.solve import SolveSettings
    from icmbrahzzer.ui.tk_app import App

    app = App(root)
    app.t = Tournament(entrants=3, players_left=3, payouts=[50, 30, 20], sb=50, bb=100, ante=100, button=0,
                       table=[Player(f"P{i}", 1500) for i in range(3)])
    app.load_model_into_ui()
    tab = app.solver_tab
    tab.v_preset.set("Push / fold + SB limp")
    tab._preset_picked()
    tab.solve_settings = SolveSettings(iterations=60, target_pct=0.0, check_every=30, threads=2)

    def wait():
        for _ in range(1200):
            root.update()
            if not tab.busy:
                return
            time.sleep(0.05)

    tab.solve()
    wait()
    assert tab.res is not None and tab.solver.iterations > 0
    nd = tab.solver.tree.nodes[0]
    tab.v_top_act.set("All-in")
    tab.v_top_pct.set("50")
    tab.lock_top()
    assert 0 in tab.solver.locks
    tab.solve()
    wait()
    from icmbrahzzer.solver import cards
    assert cards.range_pct(tab.res.strategy[0][nd.actions.index("All-in")]) == pytest.approx(50, abs=0.5)
    saved = tab.to_dict()
    assert saved["locks"] and saved["tree"]["limp"] == "sb"
    root.destroy()
