"""Generate the diagnostic panels with Matplotlib. No hardware or ROS needed."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from summarize import GUARD, read_json, rows, reference, errors

samples = rows(GUARD / "samples.csv")
run = [r for r in samples if r["mode"] == "ARMED" and r["reason"] == "running"]
profile = read_json(GUARD / "session.json")["model"]["profile"]
path = profile["path"]
t0 = float(run[0]["monotonic_time"])
time_s = [float(r["monotonic_time"]) - t0 for r in run]
x, y = ([float(r[k]) for r in run] for k in ("x", "y"))
u, lat, heading = zip(*(errors(r, path) for r in run))
end = path["start_x"] + path["length_m"]
ref_x = [x[0] + (end-x[0])*i/500 for i in range(501)]
ink, gray, blue, orange, grid = "#172F43", "#536878", "#006A84", "#C0532D", "#DFE6E9"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.labelcolor":ink,
                     "text.color":ink,"xtick.color":gray,"ytick.color":gray,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#A9B9BF",
                     "xtick.major.size":0,"ytick.major.size":0,"axes.axisbelow":True})
fig = plt.figure(figsize=(11, 6.7), facecolor="white")
fig.text(.081, .937, "Meta-AMS     /     Single-car clean run", fontsize=18, weight="bold")
fig.text(.965, .942, "WHEELTEC 05     /     GROUND 008     /     16 DEC 2026", ha="right", fontsize=9, color=gray)
fig.text(.081,.875,"A    Recorded path in model coordinates", fontsize=12, weight="bold")
ax = fig.add_axes([.081,.527,.884,.31])
ax.set_xlim(-8.93,-1.49)
ax.set_ylim(-1.355,.235)
ax.set_aspect("equal", adjustable="box")
ax.set_yticks([0,-.4,-.8,-1.2])
ax.set_xticks([-8.75,-7.75,-6.75,-5.75,-4.75,-3.75,-2.75,-1.75])
ax.grid(color=grid, lw=.7)
ax.plot(x,y,color=blue,lw=2.4, label="Mocap path")
ax.plot(ref_x,[reference(j,path)[1] for j in ref_x],lw=1.5,color=orange,dashes=(4,3),label="Reference")
ax.scatter([x[0]],[y[0]],s=38,facecolors="white",edgecolors=blue,linewidths=1.6,zorder=5)
ax.scatter([x[-1]],[y[-1]],s=55,marker="X",color=ink,zorder=5)
ax.annotate("Last running sample\n%.2f%% of lane-change segment"%(100*max(u)),(x[-1],y[-1]),
            xytext=(-3.72,-.22),fontsize=9.5,ha="left",va="top",
            arrowprops=dict(arrowstyle="-",lw=.9,color=gray,shrinkB=6))
ax.set_xlabel("Longitudinal position x (m)", labelpad=7)
ax.set_ylabel("Lateral position y (m)", labelpad=7)
ax.legend(loc="lower left",frameon=False,ncol=2,handlelength=2.5,fontsize=9.5)
fig.text(.081,.381,"B    Speed during the running interval", fontsize=12, weight="bold")
fig.text(.567,.381,"C    Lateral tracking error", fontsize=12, weight="bold")
b = fig.add_axes([.081,.125,.397,.220])
c = fig.add_axes([.567,.125,.398,.220])
for panel in (b,c):
    panel.grid(color=grid,lw=.7)
    panel.set_xlim(0,time_s[-1])
    panel.set_xticks(list(range(0,36,5)))
    panel.set_xlabel("Time from first running sample (s)", labelpad=5)
b.plot(time_s,[float(r["vx_body"]) for r in run],lw=1.05,color=blue,label="Mocap estimate")
b.plot(time_s,[float(r["speed"]) for r in run],color=orange,lw=1.65,label="Guard command")
b.set_ylim(-.015,.206)
b.set_ylabel("Forward speed (m/s)")
b.legend(loc="lower right",frameon=False,fontsize=9)
c.axhline(0,color=gray,lw=1,ls="--")
c.plot(time_s,[100*r for r in lat],color=blue,lw=1.5)
c.set_ylim(-6.6,4)
c.set_yticks([-6,-4,-2,0,2,4])
c.set_ylabel("y minus reference (cm)")
fig.text(.081,.021,"Guard log: ARMED / running only.    Operator stop followed the displayed interval.    Completion flag: false.",fontsize=9,color=gray)
fig.savefig(Path(__file__).with_name("ground_008.png"), dpi=165)
