from Settings import np, plt, ProcessColors;
import Settings as stg;

class ConvexHull:
    def __init__(self, pointcloud, convexhull = None):
        self.pointcloud = [tuple(point) for point in pointcloud];

        if (convexhull is None):
            self.convexhull = list();

        else:
            self.convexhull = [tuple(point) for point in convexhull];

    def __str__(self):
        return f"Size of PointCloud: {len(self.pointcloud)}\nNumber of Points in Convex Hull: {len(self.convexhull)}";

    def plot(self, Title = "", LineColor = ProcessColors.DEFAULTLINECOLOR.value, PointColor = ProcessColors.DEFAULTPOINTCOLOR.value, SkipClear = False, SkipShow = False, CloseHull = True, PauseInterval = 5):
        PlotReferences = list();

        if (not SkipClear):
            plt.clf();

        PointCloud = np.array(self.pointcloud);
        plt.title(Title);
        Scatter = plt.scatter(PointCloud[:, 0], PointCloud[:, 1], color = PointColor, marker = ".");
        PlotReferences.append(Scatter);
        CopyHull = stg.deepcopy(self.convexhull);

        if (CloseHull):
            CopyHull.append(CopyHull[0]);

        for i, Point in enumerate(CopyHull[:-1]):
            NextPoint = CopyHull[i + 1];
            t = np.linspace(-1, 0, 100);
            r = np.vectorize(lambda t: (NextPoint[0] + t * (NextPoint[0] - Point[0]), NextPoint[1] + t * (NextPoint[1] - Point[1])));
            (Line,) = plt.plot(r(t)[0], r(t)[1], color = LineColor);
            PlotReferences.append(Line);

        if (not SkipShow):
            plt.show(block = False);
            plt.pause(PauseInterval);

        return PlotReferences;

    def incrementalmethod(self, ShowProcess = False):
        PlotSpeed = 0.05 if (len(self.pointcloud) > 30) else (0.4);
        PlotInfo = len(self.pointcloud) - 3;

        if (len(self.pointcloud) <= 2):
            self.convexhull = list.copy(self.pointcloud);
            return self.convexhull;

        self.pointcloud.sort();
        ConvexHull = stg.Utilities.sortpoints([self.pointcloud[0], self.pointcloud[1], self.pointcloud[2]]).tolist();
        ConvexHull = [tuple(ConvexHull[0]), tuple(ConvexHull[1]), tuple(ConvexHull[2])];

        for j, Point in enumerate(self.pointcloud[3:]):
            MergeLines = list();
            VisibleEdges = list();
            ConvexHull.append(ConvexHull[0]);

            for i, HullPoint in enumerate(ConvexHull[:-1]):
                res = stg.Utilities.crossproduct(Point, HullPoint, ConvexHull[i + 1]);
                VisibleEdges.append(res[1]) if (res[0] < 0) else ();
                VisibleEdges.append(res[2]) if (res[0] < 0) else ();

            if (ShowProcess):
                self.convexhull = ConvexHull;
                self.plot(Title = f"Adding Points To The Hull ({j + 1}/{PlotInfo})", SkipShow = True);
                plt.scatter([Point[0]], [Point[1]], color = ProcessColors.POINTSELECTED.value);
                (Line1,) = plt.plot([Point[0], VisibleEdges[0][0]], [Point[1], VisibleEdges[0][1]], color = ProcessColors.CORRECT.value);
                plt.pause(PlotSpeed);
                MergeLines.append(Line1);

            if (len(VisibleEdges) > 2):
                for Edge in VisibleEdges[1:-1:2]:
                    if (ShowProcess):
                        (Line,) = plt.plot([Point[0], Edge[0]], [Point[1], Edge[1]], color = ProcessColors.INCORRECT.value);
                        plt.pause(PlotSpeed);
                        MergeLines.append(Line);

                    ConvexHull.remove(Edge);

            if (ShowProcess):
                (Line2,) = plt.plot([Point[0], VisibleEdges[-1][0]], [Point[1], VisibleEdges[-1][1]], color = ProcessColors.CORRECT.value);
                plt.pause(PlotSpeed);
                MergeLines.append(Line2);

                for Line in MergeLines:
                    Line.remove();

            ConvexHull.insert(ConvexHull.index(VisibleEdges[0]) + 1, Point);
            ConvexHull = ConvexHull[:-1];

        self.convexhull = ConvexHull;

        if (ShowProcess):
            self.plot(Title = "Convex Hull (Incremental Algorithm)");

        return ConvexHull;

    def giftwrapping(self, ShowProcess = False):
        PlotSpeed = 0.02 if (len(self.pointcloud) > 30) else (0.08);
        PlotInfo = len(self.pointcloud) - 1;

        if (len(self.pointcloud) <= 2):
            self.convexhull = list.copy(self.pointcloud);
            return self.convexhull;

        MinPoint = min(self.pointcloud);
        ConvexHull = list();

        while (True):
            BestGuessLine = None;
            ConvexHull.append(MinPoint);
            NextPoint = self.pointcloud[0];

            if (ShowProcess):
                self.convexhull = ConvexHull;
                self.plot(Title = f"Finding Next Edge For Hull Point #{len(ConvexHull)} (1/{PlotInfo})", CloseHull = False, SkipShow = True);
                plt.scatter([MinPoint[0]], [MinPoint[1]], color = ProcessColors.POINTSELECTED.value);

            for i, Point in enumerate(self.pointcloud):
                if (NextPoint == MinPoint or stg.Utilities.crossproduct(MinPoint, NextPoint, Point)[0] > 0):
                    NextPoint = Point;

                    if (ShowProcess):
                        plt.title(f"Finding Next Edge For Hull Point #{len(ConvexHull)} ({i}/{PlotInfo})");
                        BestGuessLine.remove() if (BestGuessLine is not None) else ();
                        (BestGuessLine,) = plt.plot([MinPoint[0], NextPoint[0]], [MinPoint[1], NextPoint[1]], color = ProcessColors.CORRECT.value);
                        plt.pause(PlotSpeed);

                elif (ShowProcess):
                    plt.title(f"Finding Next Edge For Hull Point #{len(ConvexHull)} ({i}/{PlotInfo})");
                    (Line,) = plt.plot([MinPoint[0], Point[0]], [MinPoint[1], Point[1]], color = ProcessColors.PROCESSING.value);
                    plt.pause(PlotSpeed);
                    Line.remove();

            MinPoint = NextPoint;

            if (MinPoint == ConvexHull[0]):
                break;

        self.convexhull = ConvexHull;

        if (ShowProcess):
            self.plot(Title = "Convex Hull (Gift Wrapping)");

        return ConvexHull;

    def grahamscan(self, ShowProcess = False):
        PlotSpeed = 0.06 if (len(self.pointcloud) > 30) else (0.1);

        if (len(self.pointcloud) <= 2):
            self.convexhull = list.copy(self.pointcloud);
            return self.convexhull;

        PointCloud = np.array(self.pointcloud);
        LowestPoint = PointCloud[np.lexsort((PointCloud[:, 1],))][0];
        PointCloud = PointCloud.tolist();
        PointCloud.remove(LowestPoint.tolist());
        PointCloud = stg.Utilities.sortpoints(PointCloud, LowestPoint);
        ConvexHull = [tuple(LowestPoint.tolist()), tuple(PointCloud[0].tolist()), tuple(PointCloud[1].tolist())];

        for Point in PointCloud[2:]:
            if (ShowProcess):
                self.convexhull = ConvexHull;
                self.plot(Title = "Generating Convex Hull (Graham Scan)", CloseHull = False, SkipShow = True);
                plt.scatter([Point[0]], [Point[1]], color = ProcessColors.POINTSELECTED.value);
                (Line,) = plt.plot([ConvexHull[-1][0], Point[0]], [ConvexHull[-1][1], Point[1]], color = ProcessColors.PROCESSING.value);
                plt.pause(PlotSpeed);
                Line.remove();

            while (stg.Utilities.crossproduct(Point, ConvexHull[-2], ConvexHull[-1])[0] < 0 and len(ConvexHull) > 1):
                if (ShowProcess):
                    plt.gca().get_lines()[-1].remove();
                    (Line,) = plt.plot([ConvexHull[-2][0], Point[0]], [ConvexHull[-2][1], Point[1]], color = ProcessColors.PROCESSING.value);
                    plt.pause(PlotSpeed);
                    Line.remove();

                ConvexHull.pop();

            ConvexHull.append(tuple(Point.tolist()));

        self.convexhull = ConvexHull;

        if (ShowProcess):
            self.plot(Title = "Convex Hull (Graham Scan)");

        return ConvexHull;

    def divideandconquer(self, ShowProcess = False):
        PlotSpeed = 0.06 if (len(self.pointcloud) > 30) else (0.2);

        def merge(LeftHull, RightHull, ShowProcess = False):
            LeftPoint = min(RightHull);
            RightPoint = max(LeftHull);
            RightHull.reverse();
            ModLeft = len(LeftHull);
            ModRight = len(RightHull);
            i, j = LeftHull.index(RightPoint), RightHull.index(LeftPoint);
            UpperTangent = list();
            PlotRef1, PlotRef2 = list(), list();
            PlotUpperLine = ();

            if (ShowProcess):
                PlotRef1 = ConvexHull(LeftHull, LeftHull).plot(Title = "Left Hull", PointColor = ProcessColors.INCORRECT.value, SkipClear = True, PauseInterval = PlotSpeed);
                PlotRef2 = ConvexHull(RightHull, RightHull).plot(Title = "Right Hull", PointColor = ProcessColors.INCORRECT.value, SkipClear = True, PauseInterval = PlotSpeed);
                plt.gca().set_title("Merging Hulls");

            while (True):
                if (ShowProcess):
                    (Line,) = plt.plot([LeftHull[i][0], RightHull[j][0]], [LeftHull[i][1], RightHull[j][1]], color = ProcessColors.PROCESSING.value);
                    plt.pause(PlotSpeed);
                    Line.remove();

                if (stg.Utilities.crossproduct(LeftHull[i], RightHull[j], RightHull[(j + 1) % ModRight])[0] < 0):
                    j = (j + 1) % ModRight;

                elif (stg.Utilities.crossproduct(RightHull[j], LeftHull[(i + 1) % ModLeft], LeftHull[i])[0] < 0):
                    i = (i + 1) % ModLeft;

                else:
                    UpperTangent = [RightHull[j], LeftHull[i]];
                    break;

            if (ShowProcess):
                (PlotUpperLine,) = plt.plot([LeftHull[i][0], RightHull[j][0]], [LeftHull[i][1], RightHull[j][1]], color = ProcessColors.CORRECT.value);
                plt.pause(PlotSpeed);

            LeftHull.reverse();
            RightHull.reverse();
            i, j = LeftHull.index(RightPoint), RightHull.index(LeftPoint);
            LowerTangent = list();

            while (True):
                if (ShowProcess):
                    (Line,) = plt.plot([LeftHull[i][0], RightHull[j][0]], [LeftHull[i][1], RightHull[j][1]], color = ProcessColors.PROCESSING.value);
                    plt.pause(PlotSpeed);
                    Line.remove();

                if (stg.Utilities.crossproduct(LeftHull[i], RightHull[j], RightHull[(j + 1) % ModRight])[0] > 0):
                    j = (j + 1) % ModRight;

                elif (stg.Utilities.crossproduct(RightHull[j], LeftHull[(i + 1) % ModLeft], LeftHull[i])[0] > 0):
                    i = (i + 1) % ModLeft;

                else:
                    LowerTangent = [RightHull[j], LeftHull[i]];
                    break;

            if (ShowProcess):
                (Line,) = plt.plot([LeftHull[i][0], RightHull[j][0]], [LeftHull[i][1], RightHull[j][1]], color = ProcessColors.CORRECT.value);
                plt.pause(PlotSpeed);
                PlotUpperLine.remove();
                Line.remove();

            LeftHull.reverse();
            i, j = LeftHull.index(UpperTangent[1]), RightHull.index(LowerTangent[0]);
            MergedHull = [LowerTangent[1]];

            while (RightHull[j] != UpperTangent[0]):
                MergedHull.append(RightHull[j]);
                j = (j + 1) % ModRight;

            MergedHull.append(UpperTangent[0]);

            while (LeftHull[i] != LowerTangent[1]):
                MergedHull.append(LeftHull[i]);
                i = (i + 1) % ModLeft;

            for Ref in (PlotRef1 + PlotRef2):
                Ref.remove();

            return MergedHull;

        def divideandconquer_recursive(self, ShowProcess = False):
            NLen = len(self.pointcloud);

            if (NLen <= 2):
                self.convexhull = self.pointcloud;
                return self.pointcloud;

            Size = stg.floor((NLen - 1) / 2);
            LeftHull = divideandconquer_recursive(ConvexHull(self.pointcloud[: Size]), ShowProcess = ShowProcess);
            RightHull = divideandconquer_recursive(ConvexHull(self.pointcloud[Size : ]), ShowProcess = ShowProcess);

            MergedHull = merge(LeftHull, RightHull, ShowProcess);
            self.convexhull = MergedHull;

            if (ShowProcess):
                PlotRef3 = self.plot(Title = "Merged Hull", SkipClear = True, PauseInterval = 0.08);

                for Ref in PlotRef3:
                    Ref.remove();

            return MergedHull;

        self.pointcloud.sort();

        if (ShowProcess):
            PointCloud = np.array(self.pointcloud);
            plt.title("Generating Convex Hull (Divide and Conquer)");
            plt.scatter(PointCloud[:, 0], PointCloud[:, 1], color = "blue", marker = ".");

        Hull = divideandconquer_recursive(self, ShowProcess = ShowProcess);

        if (ShowProcess):
            self.plot(Title = "Convex Hull (Divide and Conquer)");

        return Hull;