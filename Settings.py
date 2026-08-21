from copy import deepcopy;
from math import floor, acos, hypot;
from enum import Enum;
import matplotlib.pyplot as plt;
import numpy as np;
plt.rcParams["figure.dpi"] = 150;

class ProcessColors(Enum):
        DEFAULTPOINTCOLOR = "blue";
        DEFAULTLINECOLOR = "black";
        POINTSELECTED = "magenta";
        CORRECT = "green";
        INCORRECT = "red";
        PROCESSING = "orange";

class Utilities:
    @staticmethod
    def randompointcloud(NPoints, MinCoord = -5, MaxCoord = 5):
        if (type(NPoints) is not int or NPoints <= 0):
            NPoints = 3;

        RandomPoints = np.random.uniform(low = MinCoord, high = MaxCoord, size = (NPoints, 2)).tolist();
        i = 0;

        while (i < len(RandomPoints)):
            RandomPoints[i] = tuple(RandomPoints[i]);
            i += 1;

        return RandomPoints;

    @staticmethod
    def crossproduct(NewPoint, PolygonPoint1, PolygonPoint2):
        Vector1 = (PolygonPoint1[0] - NewPoint[0], PolygonPoint1[1] - NewPoint[1]);
        Vector2 = (PolygonPoint2[0] - NewPoint[0], PolygonPoint2[1] - NewPoint[1]);
        return [(Vector1[0] * Vector2[1] - Vector2[0] * Vector1[1]), PolygonPoint1, PolygonPoint2];

    @staticmethod
    def sortpoints(PointCloud, ReferencePoint = None):
        PointCloud = np.array(PointCloud);

        if (ReferencePoint is None):
            ReferencePoint = np.mean(PointCloud, axis = 0);

        return PointCloud[np.argsort(np.arctan2(PointCloud[:, 1] - ReferencePoint[1], PointCloud[:, 0] - ReferencePoint[0]))];