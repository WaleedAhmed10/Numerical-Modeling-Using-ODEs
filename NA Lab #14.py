"""
Lab 14 - Numerical Modeling of Cooling and Heating Processes Using ODEs
Newton's Law of Cooling solved with the Taylor Series Method

ODE:        dT/dt = -k (T - Ta),   T(0) = T0
Analytical: T(t)  = Ta + (T0 - Ta) * exp(-k t)

Taylor series method of order p:
    T_{n+1} = T_n + h*T' + h^2/2! * T'' + ... + h^p/p! * T^(p)
For this ODE the derivatives are exact and simple:
    T^(j) = (-k)^j (T - Ta)

Run:   python cooling_taylor_gui.py          (opens the GUI)
       python cooling_taylor_gui.py --test   (console self-test, no GUI)
Needs: numpy, matplotlib (tkinter ships with most Python installs)
"""
import sys
import math
import numpy as np

# --------------------------------------------------------------------------
# 1. ODE model, Taylor solver, analytical solution, error analysis
# --------------------------------------------------------------------------

def ode_rhs(T, Ta, k):
    """Right-hand side f(t, T) = -k (T - Ta)."""
    return -k * (T - Ta)


def taylor_derivatives(T, Ta, k, order):
    """[T', T'', ..., T^(order)] at the current point (T^(j) = (-k)^j (T-Ta))."""
    return [((-k) ** j) * (T - Ta) for j in range(1, order + 1)]


def taylor_solve(T0, Ta, k, t_end, h, order=2):
    """Taylor series method of given order. Returns (t, T) arrays."""
    n = int(round(t_end / h))
    t = np.linspace(0.0, n * h, n + 1)
    T = np.zeros(n + 1)
    T[0] = T0
    for i in range(n):
        ders = taylor_derivatives(T[i], Ta, k, order)
        step = sum((h ** (j + 1)) / math.factorial(j + 1) * d
                   for j, d in enumerate(ders))
        T[i + 1] = T[i] + step
    return t, T


def analytical(t, T0, Ta, k):
    return Ta + (T0 - Ta) * np.exp(-k * np.asarray(t))


def error_stats(T_num, T_exact):
    err = np.abs(T_num - T_exact)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(T_exact != 0, err / np.abs(T_exact) * 100.0, 0.0)
    return {
        "abs": err,
        "rel": rel,
        "max_abs": float(err.max()),
        "mean_abs": float(err.mean()),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "max_rel": float(rel.max()),
        "final_abs": float(err[-1]),
    }


def convergence_study(T0, Ta, k, t_end, orders=(1, 2, 3, 4), n_halvings=6, h0=None):
    """Max error vs step size for each order; returns dict and the h list."""
    if h0 is None:
        h0 = t_end / 5.0
    hs = [h0 / (2 ** i) for i in range(n_halvings)]
    result = {}
    for p in orders:
        errs = []
        for h in hs:
            t, T = taylor_solve(T0, Ta, k, t_end, h, p)
            errs.append(error_stats(T, analytical(t, T0, Ta, k))["max_abs"])
        result[p] = errs
    return hs, result


def observed_order(hs, errs):
    """Average observed order of convergence from consecutive step halvings."""
    rates = []
    for i in range(len(hs) - 1):
        if errs[i] > 1e-13 and errs[i + 1] > 1e-13:
            rates.append(math.log(errs[i] / errs[i + 1]) / math.log(hs[i] / hs[i + 1]))
    return float(np.mean(rates)) if rates else float("nan")


ALGORITHM_TEXT = """\
FORMULATION OF THE ODE
  Heat loss of the rod is proportional to (T - Ta):
      dT/dt = -k (T - Ta),   T(0) = T0
  T  : rod temperature (deg C)   Ta : ambient temperature (deg C)
  k  : cooling constant (1/time)
  (If T0 < Ta the same equation describes HEATING.)

ANALYTICAL SOLUTION (separable ODE)
      T(t) = Ta + (T0 - Ta) * exp(-k t)

TAYLOR SERIES METHOD (order p) - STEP-WISE ALGORITHM
  Step 1. Input T0, Ta, k, final time t_end, step size h, order p.
  Step 2. Compute number of steps N = t_end / h.  Set t0 = 0, T(0) = T0.
  Step 3. Differentiate the ODE repeatedly:
              T'   = -k (T - Ta)
              T''  = (-k)^2 (T - Ta)
              T^(j)= (-k)^j (T - Ta)
  Step 4. For n = 0, 1, ..., N-1 :
              T(n+1) = T(n) + h*T'(n) + h^2/2! * T''(n) + ... + h^p/p! * T^(p)(n)
              t(n+1) = t(n) + h
  Step 5. Evaluate the analytical solution at every t(n).
  Step 6. Error analysis:
              absolute error  e_n = |T_num(n) - T_exact(n)|
              relative error  = e_n / |T_exact(n)| * 100 %
              max, mean and RMS error
  Step 7. Repeat with smaller h to show convergence:
              local truncation error ~ h^(p+1), global error ~ h^p
  Step 8. Plot numerical vs analytical solution and the error.

NOTES
  Order 1 Taylor = Euler's method.
  Order 2 Taylor: T(n+1) = T(n) + h*T' + h^2/2*T''
  Since T^(j) = (-k)^j (T-Ta), each step multiplies the excess temperature by
  the Taylor polynomial of exp(-k h), which is why accuracy improves with p.
"""

DEFAULTS = dict(T0=200.0, Ta=25.0, k=0.1, t_end=30.0, h=2.0, order=2)

# --------------------------------------------------------------------------
# 2. GUI
# --------------------------------------------------------------------------

def run_gui():
    import tkinter as tk
    from tkinter import ttk, messagebox
    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

    class App(tk.Tk):
        def __init__(self):
            super().__init__()
            self.title("Lab 14 - Newton's Law of Cooling | Taylor Series Method")
            self.geometry("1200x780")
            self.minsize(1000, 650)
            self.vars = {}
            self._build_inputs()
            self._build_tabs()
            self.run()

        def _build_inputs(self):
            side = ttk.Frame(self, padding=10)
            side.pack(side="left", fill="y")
            ttk.Label(side, text="Parameters", font=("Segoe UI", 13, "bold")).pack(anchor="w", pady=(0, 6))
            ttk.Label(side, text="dT/dt = -k (T - Ta)", font=("Consolas", 11)).pack(anchor="w", pady=(0, 10))

            fields = [("T0", "Initial temperature T0 (°C)"),
                      ("Ta", "Ambient temperature Ta (°C)"),
                      ("k", "Cooling constant k (1/time)"),
                      ("t_end", "Final time"),
                      ("h", "Step size h")]
            for key, label in fields:
                ttk.Label(side, text=label).pack(anchor="w")
                v = tk.StringVar(value=str(DEFAULTS[key]))
                self.vars[key] = v
                ttk.Entry(side, textvariable=v, width=22).pack(anchor="w", pady=(0, 6))

            ttk.Label(side, text="Taylor order").pack(anchor="w")
            self.order = tk.IntVar(value=DEFAULTS["order"])
            ttk.Combobox(side, textvariable=self.order, values=[1, 2, 3, 4],
                         state="readonly", width=19).pack(anchor="w", pady=(0, 6))

            self.overlay = tk.BooleanVar(value=False)
            ttk.Checkbutton(side, text="Overlay all orders (1-4)",
                            variable=self.overlay, command=self.run).pack(anchor="w", pady=4)

            ttk.Button(side, text="Run / Update", command=self.run).pack(fill="x", pady=(10, 4))
            ttk.Button(side, text="Reset defaults", command=self.reset).pack(fill="x", pady=4)

            ttk.Separator(side).pack(fill="x", pady=10)
            ttk.Label(side, text="Presets", font=("Segoe UI", 10, "bold")).pack(anchor="w")
            ttk.Button(side, text="Cooling hot rod (200 → 25)",
                       command=lambda: self.preset(200, 25, 0.1)).pack(fill="x", pady=2)
            ttk.Button(side, text="Heating cold rod (10 → 100)",
                       command=lambda: self.preset(10, 100, 0.1)).pack(fill="x", pady=2)

            self.summary = tk.StringVar()
            ttk.Label(side, textvariable=self.summary, justify="left",
                      font=("Consolas", 9), wraplength=230).pack(anchor="w", pady=14)

        def preset(self, T0, Ta, k):
            self.vars["T0"].set(str(T0))
            self.vars["Ta"].set(str(Ta))
            self.vars["k"].set(str(k))
            self.run()

        def reset(self):
            for key in self.vars:
                self.vars[key].set(str(DEFAULTS[key]))
            self.order.set(DEFAULTS["order"])
            self.overlay.set(False)
            self.run()

        def _build_tabs(self):
            self.nb = ttk.Notebook(self)
            self.nb.pack(side="right", fill="both", expand=True, padx=6, pady=6)

            # Graph tab
            f1 = ttk.Frame(self.nb)
            self.nb.add(f1, text="Graphs")
            self.fig = Figure(figsize=(7, 6), dpi=100)
            self.ax1 = self.fig.add_subplot(211)
            self.ax2 = self.fig.add_subplot(212)
            self.canvas = FigureCanvasTkAgg(self.fig, master=f1)
            self.canvas.get_tk_widget().pack(fill="both", expand=True)
            NavigationToolbar2Tk(self.canvas, f1)

            f2 = ttk.Frame(self.nb)
            self.nb.add(f2, text="Results table")
            cols = ("t", "Numerical", "Analytical", "Abs error", "Rel error %")
            self.tree = ttk.Treeview(f2, columns=cols, show="headings")
            for c in cols:
                self.tree.heading(c, text=c)
                self.tree.column(c, width=120, anchor="center")
            sb = ttk.Scrollbar(f2, orient="vertical", command=self.tree.yview)
            self.tree.configure(yscrollcommand=sb.set)
            self.tree.pack(side="left", fill="both", expand=True)
            sb.pack(side="right", fill="y")

            f3 = ttk.Frame(self.nb)
            self.nb.add(f3, text="Error analysis")
            self.fig2 = Figure(figsize=(7, 4), dpi=100)
            self.ax3 = self.fig2.add_subplot(111)
            self.canvas2 = FigureCanvasTkAgg(self.fig2, master=f3)
            self.canvas2.get_tk_widget().pack(fill="both", expand=True)
            self.err_text = tk.Text(f3, height=11, font=("Consolas", 10))
            self.err_text.pack(fill="x")

            f4 = ttk.Frame(self.nb)
            self.nb.add(f4, text="ODE & Algorithm")
            txt = tk.Text(f4, font=("Consolas", 10), wrap="word")
            txt.insert("1.0", ALGORITHM_TEXT)
            txt.configure(state="disabled")
            txt.pack(fill="both", expand=True)

        def read_params(self):
            try:
                T0 = float(self.vars["T0"].get())
                Ta = float(self.vars["Ta"].get())
                k = float(self.vars["k"].get())
                t_end = float(self.vars["t_end"].get())
                h = float(self.vars["h"].get())
            except ValueError:
                raise ValueError("All parameters must be numbers.")
            if k <= 0:
                raise ValueError("k must be positive.")
            if t_end <= 0 or h <= 0:
                raise ValueError("Final time and h must be positive.")
            if h > t_end:
                raise ValueError("h must not exceed the final time.")
            if t_end / h > 100000:
                raise ValueError("Too many steps (max 100000). Increase h.")
            return T0, Ta, k, t_end, h

        def run(self):
            try:
                T0, Ta, k, t_end, h = self.read_params()
            except ValueError as e:
                messagebox.showerror("Invalid input", str(e))
                return
            p = int(self.order.get())

            t, T = taylor_solve(T0, Ta, k, t_end, h, p)
            Te = analytical(t, T0, Ta, k)
            st = error_stats(T, Te)

            # fine curve for analytical solution
            tf = np.linspace(0, t[-1], 400)
            Tf = analytical(tf, T0, Ta, k)

            self.ax1.clear(); self.ax2.clear()
            self.ax1.plot(tf, Tf, "k-", lw=2, label="Analytical")
            self.ax1.axhline(Ta, color="gray", ls=":", label=f"Ambient Ta={Ta:g}")
            if self.overlay.get():
                for q, col in zip((1, 2, 3, 4), ("tab:red", "tab:orange", "tab:green", "tab:blue")):
                    tq, Tq = taylor_solve(T0, Ta, k, t_end, h, q)
                    self.ax1.plot(tq, Tq, "o--", ms=4, color=col, label=f"Taylor order {q}")
                    eq = np.abs(Tq - analytical(tq, T0, Ta, k))
                    self.ax2.semilogy(tq, np.maximum(eq, 1e-17), "o-", ms=3, color=col, label=f"Order {q}")
            else:
                self.ax1.plot(t, T, "ro--", ms=5, label=f"Taylor order {p} (h={h:g})")
                self.ax2.semilogy(t, np.maximum(st["abs"], 1e-17), "ro-", ms=4, label=f"Order {p}")
            self.ax1.set_title("Newton's Law of Cooling: numerical vs analytical")
            self.ax1.set_xlabel("Time"); self.ax1.set_ylabel("Temperature (°C)")
            self.ax1.grid(alpha=0.3); self.ax1.legend()
            self.ax2.set_title("Absolute error |T_num - T_exact| (log scale)")
            self.ax2.set_xlabel("Time"); self.ax2.set_ylabel("Error (°C)")
            self.ax2.grid(alpha=0.3, which="both"); self.ax2.legend()
            self.fig.tight_layout()
            self.canvas.draw()

            # --- table ---
            self.tree.delete(*self.tree.get_children())
            for ti, a, b, e, r in zip(t, T, Te, st["abs"], st["rel"]):
                self.tree.insert("", "end", values=(f"{ti:.4f}", f"{a:.6f}", f"{b:.6f}",
                                                    f"{e:.3e}", f"{r:.4e}"))

            # --- error analysis tab ---
            hs, res = convergence_study(T0, Ta, k, t_end, h0=t_end / 5.0)
            self.ax3.clear()
            lines = [f"Current run: order {p}, h = {h:g}",
                     f"  Max abs error  : {st['max_abs']:.4e} °C",
                     f"  Mean abs error : {st['mean_abs']:.4e} °C",
                     f"  RMS error      : {st['rmse']:.4e} °C",
                     f"  Max rel error  : {st['max_rel']:.4e} %",
                     f"  Error at t_end : {st['final_abs']:.4e} °C",
                     "", "Convergence study (step halving, max error):"]
            for q, col in zip((1, 2, 3, 4), ("tab:red", "tab:orange", "tab:green", "tab:blue")):
                errs = [max(e, 1e-17) for e in res[q]]
                self.ax3.loglog(hs, errs, "o-", color=col, label=f"Order {q}")
                lines.append(f"  Order {q}: observed convergence rate ≈ {observed_order(hs, res[q]):.2f} "
                             f"(theory: {q})")
            self.ax3.set_xlabel("Step size h"); self.ax3.set_ylabel("Max absolute error")
            self.ax3.set_title("Error vs step size (slope = order of accuracy)")
            self.ax3.grid(alpha=0.3, which="both"); self.ax3.legend()
            self.fig2.tight_layout(); self.canvas2.draw()
            self.err_text.delete("1.0", "end")
            self.err_text.insert("1.0", "\n".join(lines))

            self.summary.set(f"Order {p}, h={h:g}\nMax err: {st['max_abs']:.3e}\n"
                             f"RMSE:    {st['rmse']:.3e}\nT(end): {T[-1]:.4f}\n"
                             f"Exact:  {Te[-1]:.4f}")

    App().mainloop()


# --------------------------------------------------------------------------
# 3. Console self-test
# --------------------------------------------------------------------------

def self_test():
    d = DEFAULTS
    print("Newton cooling, Taylor series method - self test")
    print(f"T0={d['T0']}, Ta={d['Ta']}, k={d['k']}, t_end={d['t_end']}, h={d['h']}")
    for p in (1, 2, 3, 4):
        t, T = taylor_solve(d["T0"], d["Ta"], d["k"], d["t_end"], d["h"], p)
        s = error_stats(T, analytical(t, d["T0"], d["Ta"], d["k"]))
        print(f"order {p}: T(end)={T[-1]:.6f}  max err={s['max_abs']:.3e}  rmse={s['rmse']:.3e}")
    hs, res = convergence_study(d["T0"], d["Ta"], d["k"], d["t_end"])
    for p in (1, 2, 3, 4):
        print(f"order {p}: observed convergence rate = {observed_order(hs, res[p]):.2f}")


if __name__ == "__main__":
    if "--test" in sys.argv:
        self_test()
    else:
        run_gui()
