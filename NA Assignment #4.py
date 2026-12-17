"""
Assignment 4 - Taylor Series ODE Solver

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

import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
from decimal import Decimal
from math import factorial

import sympy as sp
from sympy.parsing.sympy_parser import (parse_expr, standard_transformations,
                                        implicit_multiplication_application,
                                        convert_xor, rationalize)

x, y, C = sp.symbols("x y C")
RULES = standard_transformations + (implicit_multiplication_application,
                                    convert_xor, rationalize)


def to_expression(text, allowed=()):
    expr = parse_expr(text, local_dict={"x": x, "y": y, "e": sp.E, "ln": sp.log},
                      transformations=RULES)
    unknown = expr.free_symbols - set(allowed)
    if unknown:
        raise ValueError(f"Unknown symbol in '{text}': {', '.join(map(str, unknown))}")
    return expr


def rounded(value, places):
    if value.free_symbols:
        return str(value)
    number = sp.N(value, places + 30)
    if not (number.is_real and number.is_finite):
        raise ValueError("The result is undefined or not real at the given point.")
    text = f"{Decimal(str(number)):.{places}f}"
    return text.lstrip("-") if float(text) == 0 else text


def solve(ode, x0_text, y0_text, places, order, point_text):
    right_side = ode.split("=", 1)[-1].strip()
    f = to_expression(right_side, allowed=(x, y))
    x0 = to_expression(x0_text.strip() or "0")
    y0 = to_expression(y0_text) if y0_text.strip() else C
    point = to_expression(point_text)
    shown = point_text.strip()
    if not 0 <= places <= 15:
        raise ValueError("Decimal places must be between 0 and 15.")
    if not 1 <= order <= 12:
        raise ValueError("Number of derivatives must be between 1 and 12.")

    out = ["GIVEN",
           f"  dy/dx = {f}",
           f"  Initial condition: y({x0}) = {y0}",
           f"  Required point: x = {shown}"]
    if y0 == C:
        out.append("  No initial value entered, so y(x0) is kept as the constant C.")

    out += ["", "STEP 1: DERIVATIVES"]
    derivative, values = f, []
    for n in range(1, order + 1):
        if n > 1:
            derivative = sp.diff(derivative, x) + sp.diff(derivative, y) * f
            if sp.count_ops(derivative) < 300:
                derivative = sp.simplify(derivative)
        value = derivative.subs({x: x0, y: y0})
        rounded(value, places)
        values.append(value)
        out += [f"  Derivative {n}:",
                f"    y^({n}) = {derivative}",
                f"    y^({n})({x0}) = {rounded(value, places)}", ""]

    step = "x" if x0 == 0 else f"(x - ({x0}))"
    terms = [f"({rounded(y0, places)})"]
    terms += [f"({rounded(v, places)})*{step}^{n}/{n}!"
              for n, v in enumerate(values, 1)]
    out += ["STEP 2: TAYLOR SERIES",
            "  y(x) = " + "\n         + ".join(terms) + "\n         + ..."]

    h = point - x0
    total = y0
    out += ["", f"STEP 3: EVALUATION AT x = {shown}  (h = x - x0 = {h})",
            f"  Term 0 = {rounded(y0, places)}"]
    for n, v in enumerate(values, 1):
        term = v * h**n / factorial(n)
        total += term
        out.append(f"  Term {n} = {rounded(term, places)}")

    slope = sum(v * h**(n - 1) / factorial(n - 1) for n, v in enumerate(values, 1))

    out += ["", "FINAL ANSWER",
            f"  y({shown})  = {rounded(sp.expand(total), places)}",
            f"  y'({shown}) = {rounded(sp.expand(slope), places)}"]
    return "\n".join(out)


def main():
    root = tk.Tk()
    root.title("Taylor Series ODE Solver")
    root.geometry("820x720")
    root.configure(bg="#10203f")

    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure("TLabelframe", background="#e3f2f3", bordercolor="#0e7c86")
    style.configure("TLabelframe.Label", background="#e3f2f3", foreground="#10203f",
                    font=("Segoe UI", 11, "bold"))
    style.configure("TLabel", background="#e3f2f3", foreground="#10203f",
                    font=("Segoe UI", 10))
    style.map("TEntry", bordercolor=[("focus", "#f59e0b")],
              lightcolor=[("focus", "#f59e0b")])

    tk.Label(root, text="Taylor Series ODE Solver", bg="#10203f", fg="white",
             font=("Segoe UI", 18, "bold")).pack(pady=(12, 0))

    form = ttk.LabelFrame(root, text="Inputs", padding=10)
    form.pack(fill="x", padx=10, pady=10)
    form.columnconfigure(1, weight=1)

    fields = [("First order ODE, dy/dx =", "x + y"),
              ("Initial x0", "0"),
              ("Initial y(x0), blank if none", "1"),
              ("Decimal places", "4"),
              ("Number of derivatives", "4"),
              ("Point x to compute at", "0.1")]
    entries = []
    for row, (label, sample) in enumerate(fields):
        ttk.Label(form, text=label).grid(row=row, column=0, sticky="w", pady=3)
        entry = ttk.Entry(form)
        entry.insert(0, sample)
        entry.grid(row=row, column=1, sticky="ew", padx=(10, 0))
        entries.append(entry)

    output = scrolledtext.ScrolledText(root, font=("Courier", 11), wrap="word",
                                       bg="#f8fafc", fg="#10203f", padx=10, pady=8)
    output.tag_configure("heading", foreground="#0e7c86", font=("Courier", 12, "bold"))
    output.tag_configure("answer", foreground="#15803d", background="#dcfce7",
                         font=("Courier", 12, "bold"))

    def on_solve(event=None):
        try:
            ode, x0, y0, places, order, point = [e.get() for e in entries]
            report = solve(ode, x0, y0, int(places), int(order), point)
        except Exception as error:
            messagebox.showerror("Input error", str(error))
            return
        output.delete("1.0", "end")
        for line in report.split("\n"):
            if line.startswith(("GIVEN", "STEP", "FINAL")):
                tag = "heading"
            elif line.startswith(("  y(", "  y'(")) and "y(x)" not in line:
                tag = "answer"
            else:
                tag = ""
            output.insert("end", line + "\n", tag)

    def on_clear():
        for entry in entries:
            entry.delete(0, "end")
        output.delete("1.0", "end")

    buttons = tk.Frame(root, bg="#10203f")
    buttons.pack()
    for text, action, normal, hover in [("Solve", on_solve, "#0e7c86", "#14b8a6"),
                                        ("Clear", on_clear, "#b91c1c", "#ef4444")]:
        button = tk.Button(buttons, text=text, command=action, bg=normal, fg="white",
                           activebackground=hover, activeforeground="white",
                           font=("Segoe UI", 11, "bold"), width=12, bd=0,
                           pady=5, cursor="hand2")
        button.pack(side="left", padx=5)
        button.bind("<Enter>", lambda e, c=hover: e.widget.config(bg=c))
        button.bind("<Leave>", lambda e, c=normal: e.widget.config(bg=c))
    output.pack(fill="both", expand=True, padx=10, pady=10)
    root.bind("<Return>", on_solve)
    root.mainloop()


if __name__ == "__main__":
    main()