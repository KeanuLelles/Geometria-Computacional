from Settings import np, plt, acos, hypot, ProcessColors;
from ConvexHull import ConvexHull;
from Voronoi import Voronoi;
import Settings as stg;

class Triangulation:
    def __init__(self, pointcloud, triangulation = None):
        self.pointcloud = [tuple(point) for point in pointcloud];

        if (triangulation is None):
            self.triangulation = list();

        else:
            self.triangulation = [[tuple(triangle[0]), tuple(triangle[1]), tuple(triangle[2])] for triangle in triangulation];

    def __str__(self):
        return f"Size of PointCloud: {len(self.pointcloud)}\nNumber of Triangles: {len(self.triangulation)}";

    def plot(self, Title = "", LineColor = ProcessColors.DEFAULTLINECOLOR.value, PointColor = ProcessColors.DEFAULTPOINTCOLOR.value, ColorTriangles = False, SkipClear = False, SkipShow = False, PauseInterval = 5):
        if (not SkipClear):
            plt.clf();

        plt.title(Title);
        PlotReferences = list();
        PointCloud = np.array(self.pointcloud);
        Scatter = plt.scatter(PointCloud[:, 0], PointCloud[:, 1], color = PointColor, marker = ".");
        PlotReferences.append(Scatter);
        CopyTriang = stg.deepcopy(self.triangulation);

        for Triangle in CopyTriang:
            Triangle.append(Triangle[0]);

            if (ColorTriangles):
                Arr = np.array(Triangle);
                (Fill,) = plt.fill(Arr[:, 0], Arr[:, 1]);
                PlotReferences.append(Fill);

            else:
                for i, Point in enumerate(Triangle[:-1]):
                    NextPoint = Triangle[i + 1];
                    t = np.linspace(-1, 0, 100);
                    r = np.vectorize(lambda t: (NextPoint[0] + t * (NextPoint[0] - Point[0]), NextPoint[1] + t * (NextPoint[1] - Point[1])));
                    (Line,) = plt.plot(r(t)[0], r(t)[1], color = LineColor);
                    PlotReferences.append(Line);

        if (not SkipShow):
            plt.show(block = False);
            plt.pause(PauseInterval);

        return PlotReferences;

    def incrementalmethod(self, ColorTriangles = False, ShowProcess = False):
        PlotSpeed = 0.1 if (len(self.pointcloud) > 30) else (0.6);
        PlotInfo = len(self.pointcloud) - 3;

        if (len(self.pointcloud) <= 2):
            self.triangulation = [list.copy(self.pointcloud)];
            return self.triangulation;

        self.pointcloud.sort();
        ConvexHull = stg.Utilities.sortpoints([self.pointcloud[0], self.pointcloud[1], self.pointcloud[2]]).tolist();
        ConvexHull = [tuple(ConvexHull[0]), tuple(ConvexHull[1]), tuple(ConvexHull[2])];
        Triangulation = [[tuple(ConvexHull[0]), tuple(ConvexHull[1]), tuple(ConvexHull[2])]];

        for j, Point in enumerate(self.pointcloud[3:]):
            MergeLines = list();
            VisibleEdges = list();
            ConvexHull.append(ConvexHull[0]);

            for i, HullPoint in enumerate(ConvexHull[:-1]):
                res = stg.Utilities.crossproduct(Point, HullPoint, ConvexHull[i + 1]);
                VisibleEdges.append(res[1]) if (res[0] < 0) else ();
                VisibleEdges.append(res[2]) if (res[0] < 0) else ();

            if (ShowProcess):
                self.triangulation = Triangulation;
                self.plot(Title = f"Adding Triangles For Each Point ({j + 1}/{PlotInfo})", ColorTriangles = ColorTriangles, SkipShow = True);
                plt.scatter([Point[0]], [Point[1]], color = ProcessColors.POINTSELECTED.value);
                (Line,) = plt.plot([Point[0], VisibleEdges[0][0]], [Point[1], VisibleEdges[0][1]], color = ProcessColors.CORRECT.value);
                plt.pause(PlotSpeed);
                MergeLines.append(Line);

            if (len(VisibleEdges) > 2):
                for i, Edge in enumerate(VisibleEdges[1:-1]):
                    ConvexHull.remove(Edge) if (Edge in ConvexHull) else ();
                    Triangle = [VisibleEdges[i], VisibleEdges[i + 2], Point];
                    Triangulation.append(Triangle) if (Triangle not in Triangulation) else ();

                    if (ShowProcess):
                        (Line,) = plt.plot([Point[0], VisibleEdges[i + 2][0]], [Point[1], VisibleEdges[i + 2][1]], color = ProcessColors.CORRECT.value);
                        plt.pause(PlotSpeed);
                        MergeLines.append(Line);

            else:
                Triangulation.append([VisibleEdges[0], VisibleEdges[1], Point]);

                if (ShowProcess):
                    (Line,) = plt.plot([Point[0], VisibleEdges[-1][0]], [Point[1], VisibleEdges[-1][1]], color = ProcessColors.CORRECT.value);
                    plt.pause(PlotSpeed);
                    MergeLines.append(Line);

            ConvexHull.insert(ConvexHull.index(VisibleEdges[0]) + 1, Point);
            ConvexHull = ConvexHull[:-1];

        self.triangulation = Triangulation;

        if (ShowProcess):
            for Line in MergeLines:
                Line.remove();

            self.plot("Triangulation (Incremental Triangulation)", ColorTriangles = ColorTriangles);

        return Triangulation;

    def trianglesplitting(self, ConvexHullOption = ConvexHull.divideandconquer, ColorTriangles = False, ShowProcess = False):
        PlotSpeed = 0.2 if (len(self.pointcloud) > 30) else (0.6);

        if (len(self.pointcloud) <= 2):
            self.triangulation = [list.copy(self.pointcloud)];
            return self.triangulation;

        if (not callable(ConvexHullOption)):
            ConvexHullOption = ConvexHull.divideandconquer;

        Hull = ConvexHullOption(ConvexHull(self.pointcloud), ShowProcess = ShowProcess);
        Tri, NonHullPoints = list(), list();
        i = 1;

        if (ShowProcess):
            plt.scatter([Hull[0][0]], [Hull[0][1]], color = ProcessColors.POINTSELECTED.value);

        while (i < len(Hull) - 1):
            if (ShowProcess and i != 1):
                plt.title("Generating Triangulation For Convex Hull");
                plt.plot([Hull[0][0], Hull[i][0]], [Hull[0][1], Hull[i][1]], color = ProcessColors.CORRECT.value);
                plt.pause(PlotSpeed);

            Tri.append([Hull[0], Hull[i], Hull[i + 1]]);
            i += 1;

        for Point in self.pointcloud:
            NonHullPoints.append(Point) if (Point not in Hull) else ();

        for i, NonHullPoint in enumerate(NonHullPoints):
            if (ShowProcess):
                self.triangulation = Tri;
                self.plot(ColorTriangles = ColorTriangles, SkipShow = True);

            for Triangle in Tri:
                if (ShowProcess):
                    Scatter = plt.scatter([NonHullPoint[0]], [NonHullPoint[1]], color = ProcessColors.POINTSELECTED.value);
                    PlotTri = Triangulation([*Triangle], [Triangle]);
                    PlotRef = PlotTri.plot(Title = f"Finding Triangle Containing Point ({i + 1}/{len(NonHullPoints)})", LineColor = ProcessColors.PROCESSING.value, PointColor = ProcessColors.INCORRECT.value, SkipClear = True, PauseInterval = PlotSpeed / 3.0);

                    for Ref in PlotRef:
                        Ref.remove();

                    Scatter.remove();

                Check1 = stg.Utilities.crossproduct(Triangle[0], Triangle[1], NonHullPoint)[0] > 0;
                Check2 = stg.Utilities.crossproduct(Triangle[1], Triangle[2], NonHullPoint)[0] > 0;
                Check3 = stg.Utilities.crossproduct(Triangle[2], Triangle[0], NonHullPoint)[0] > 0;

                if ((Check1 and Check2 and Check3) or (not Check1 and not Check2 and not Check3)):
                    if (ShowProcess):
                        plt.scatter([NonHullPoint[0]], [NonHullPoint[1]], color = ProcessColors.POINTSELECTED.value);
                        PlotTri = Triangulation([*Triangle], [Triangle]);
                        PlotTri.plot(Title = f"Drawing Connections With Found Triangle ({i + 1}/{len(NonHullPoints)})", LineColor = ProcessColors.CORRECT.value, PointColor = ProcessColors.INCORRECT.value, SkipClear = True, PauseInterval = PlotSpeed / 3.0);

                        for Point in Triangle:
                            plt.plot([NonHullPoint[0], Point[0]], [NonHullPoint[1], Point[1]], color = ProcessColors.PROCESSING.value);
                            plt.pause(PlotSpeed / 3.0);

                    Tri.remove(Triangle);
                    Tri.append([Triangle[0], Triangle[1], NonHullPoint]);
                    Tri.append([Triangle[1], Triangle[2], NonHullPoint]);
                    Tri.append([Triangle[2], Triangle[0], NonHullPoint]);
                    break;

        self.triangulation = Tri;

        if (ShowProcess):
            self.plot(Title = "Triangulation (Triangle Splitting)", ColorTriangles = ColorTriangles);

        return Tri;

    def flipdelaunay(self, TriangulationOption = trianglesplitting, ConvexHullOption = ConvexHull.divideandconquer, ColorTriangles = False, ShowProcess = False):
        def computeangles(Triangle):
            Angles = list();

            for i in range(3):
                Side1 = (Triangle[(i + 1) % 3][0] - Triangle[i][0], Triangle[(i + 1) % 3][1] - Triangle[i][1]);
                Side2 = (Triangle[(i + 2) % 3][0] - Triangle[(i + 1) % 3][0], Triangle[(i + 2) % 3][1] - Triangle[(i + 1) % 3][1]);
                Angle = acos((Side1[0] * Side2[0] + Side1[1] * Side2[1]) / (hypot(*Side1) * hypot(*Side2)));
                Angles.append(Angle);

            return Angles;

        def canflipedge(Quad):
            Previous = 0;

            for i in range(4):
                Current = stg.Utilities.crossproduct(Quad[i], Quad[(i + 1) % 4], Quad[(i + 2) % 4])[0];

                if (Current != 0):
                    if (Current * Previous < 0):
                        return False;

                    else:
                        Previous = Current;

            return True;

        PlotSpeed = 0.1 if (len(self.pointcloud) > 30) else (0.4);
        PlotInfo = 0;

        if (len(self.pointcloud) <= 2):
            self.triangulation = [list.copy(self.pointcloud)];
            return self.triangulation;

        if (not callable(TriangulationOption)):
            TriangulationOption = Triangulation.trianglesplitting;

        if (not callable(ConvexHullOption)):
            ConvexHullOption = ConvexHull.divideandconquer;

        Tri = list();
        Edges = list();
        Repeat = True;
        i = 0;

        if (TriangulationOption is Triangulation.trianglesplitting):
            Tri = TriangulationOption(self, ConvexHullOption = ConvexHullOption, ColorTriangles = ColorTriangles, ShowProcess = ShowProcess);

        else:
            Tri = TriangulationOption(self, ColorTriangles = ColorTriangles,  ShowProcess = ShowProcess);

        if (ShowProcess):
            self.triangulation = Tri;
            self.plot(Title = "Non-Delaunay Triangulation", ColorTriangles = ColorTriangles, PauseInterval = 1);

        while (i < len(Tri)):
            CurrentTriangle = Tri[i];

            for Triangle in Tri:
                Edge = set(Triangle).intersection(CurrentTriangle);

                if (len(Edge) == 2 and Edge not in Edges):
                    Edges.append(Edge);

            i += 1;

        while (Repeat):
            Repeat = False;

            for i, Edge in enumerate(Edges):
                Triangles, Indices = list(), list();

                for j, Triangle in enumerate(Tri):
                    Intersec = set(Triangle).intersection(Edge)

                    if (len(Intersec) == 2):
                        Triangles.append(Triangle);
                        Indices.append(j);

                NonEdgePoints = list(set(Triangles[0]) - Edge) + list(set(Triangles[1]) - Edge);
                Edge = list(Edge);
                FlipTriangle1, FlipTriangle2 = NonEdgePoints + [Edge[0]], NonEdgePoints + [Edge[1]];

                if (not canflipedge([Edge[0], NonEdgePoints[0], Edge[1], NonEdgePoints[1]])):
                    continue;

                Angles = computeangles(Triangles[0]) + computeangles(Triangles[1]);
                AnglesFlip = computeangles(FlipTriangle1) + computeangles(FlipTriangle2);
                Angles.sort();
                AnglesFlip.sort();

                for k in range(6):
                    if (Angles[k] < AnglesFlip[k]):
                        if (ShowProcess):
                            (Line1,) = plt.plot([Edge[0][0], Edge[1][0]], [Edge[0][1], Edge[1][1]], color = ProcessColors.INCORRECT.value);
                            plt.pause(PlotSpeed / 2.0);
                            Line1.remove();

                        Tri[Indices[0]] = FlipTriangle1;
                        Tri[Indices[1]] = FlipTriangle2;
                        Edges[i] = set(NonEdgePoints);
                        Repeat = True;

                        if (ShowProcess):
                            PlotInfo += 1;
                            self.triangulation = Tri;
                            self.plot(Title = f"Flipping Illegal Edges ({PlotInfo} Flips Performed)", ColorTriangles = ColorTriangles, SkipShow = True);
                            (Line2,) = plt.plot([NonEdgePoints[0][0], NonEdgePoints[1][0]], [NonEdgePoints[0][1], NonEdgePoints[1][1]], color = ProcessColors.CORRECT.value);
                            plt.pause(PlotSpeed);
                            Line2.remove();

                        break;

                    elif (Angles[k] > AnglesFlip[k]):
                        break;

        if (ShowProcess):
            self.triangulation = Tri;
            self.plot(Title = "Delaunay Triangulation", ColorTriangles = ColorTriangles);

        return Tri;

    def dualdelaunay(self, ColorTriangles = False, ColorCells = False, ShowProcess = False):
        self.pointcloud.sort();
        Triangulation = list();
        Vor = Voronoi(self.pointcloud);
        Vor.incrementalmethod(ColorCells = ColorCells, ShowProcess = ShowProcess);
        Graph = Vor.dualgraph(ShowProcess = ShowProcess);

        for Point in self.pointcloud:
            Temp = list();
            i = 0;

            while (i < len(Graph.edges)):
                if (Point in Graph.edges[i]):
                    Edge = list(Graph.edges[i]);
                    Edge.pop(0);
                    Edge.remove(Point);
                    Temp.append(Edge[0]);
                    Graph.edges.pop(i);
                    continue;

                i += 1;

            if (len(Temp) == 0):
                continue;

            Temp = stg.Utilities.sortpoints(Temp, Point);

            for i, Point2 in enumerate(Temp[:-1]):
                Triangulation.append([Point, tuple(Point2), tuple(Temp[i + 1])]);

        self.triangulation = Triangulation;

        if (ShowProcess):
            self.plot(Title = "Delaunay Triangulation", ColorTriangles = ColorTriangles);

        return self.triangulation;