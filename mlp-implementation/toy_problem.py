from typing import Tuple, List, NamedTuple
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

import matplotlib.pyplot as plt
import matplotlib.animation as animation



__all__ = [
    "create_dataset",
    "generate_labels",
    "plot_labels",
    "animate_training",
    "Snapshot"
]


BoolArray  = NDArray[np.bool_]
IntArray   = NDArray[np.int_]
FloatArray = NDArray[np.float64]


RNG = np.random.default_rng()


def create_dataset(size: int) -> Tuple[FloatArray, IntArray]:
    """Create a toy dataset in the space [-2,2]x[-2,2] and split the points in 4 categories"""
    data = RNG.uniform(-2, 2, size=(2,size))
    return data, generate_labels(data)


def are_points_inside_circle(points: FloatArray, center: Tuple[float, float], radius: float) -> BoolArray:
    return (
        (points[0] - center[0])**2 + (points[1] - center[1])**2 < radius**2
    )

def generate_labels(points: FloatArray) -> IntArray:
    """Split the points into one of the following categories: [0,1,2,3]"""

    points_inside_circles = (
        are_points_inside_circle(points, ( 1, 1), 0.5) |
        are_points_inside_circle(points, ( 1,-1), 0.5) |
        are_points_inside_circle(points, (-1, 1), 0.5) |
        are_points_inside_circle(points, (-1,-1), 0.5)
    )

    category0 = points_inside_circles & ((points[0]>=1) | ((points[0]<0) & (points[0]>=-1)))
    category1 = points_inside_circles & (((points[0]>0) & (points[0]<1)) | (points[0]<-1))
    category2 = (~category0) & (~category1) & (points[0]<0)
    category3 = (~category0) & (~category1) & (points[0]>=0)

    return 0*category0 + 1*category1 + 2*category2 + 3*category3


_colors = np.array(["pink", "orange", "blue", "purple"])


def plot_labels(points: FloatArray, labels: IntArray) -> plt.Axes:
    """Plot the points and their assigned labels"""
    _, ax = plt.subplots(figsize=(5,5))
    _colors = np.array(["pink", "orange", "blue", "purple"])
    ax.scatter(
        points[0],
        points[1],
        s=10,
        c=_colors[labels]
    )
    return ax


class Snapshot(NamedTuple):
    epoch: int
    labels: IntArray
    loss: float


def animate_training(points: FloatArray, snapshots: List[Snapshot], set_title: Callable[[Snapshot], str]) -> animation.FuncAnimation:
    """Animate how the labels of the points change during training"""
    snapshots = snapshots + [snapshots[-1]] * 3

    fig, ax = plt.subplots(figsize=(5,5))
    scatter = ax.scatter(points[0], points[1], s=10, animated=True)
    title = ax.set_title("", animated=True)

    def update_plot(i: int):
        scatter.set_color(_colors[snapshots[i].labels])
        title.set_text(set_title(snapshots[i]))
        return scatter, title

    return animation.FuncAnimation(
        fig=fig,
        func=update_plot,
        frames=len(snapshots),
        interval=500,
        repeat_delay=1000,
        repeat=True,
        blit=True,
        cache_frame_data=False
    )
