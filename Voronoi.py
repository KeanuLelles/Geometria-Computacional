from Settings import np, plt, hypot, ProcessColors;
from numpy.linalg import det, solve;
from Graph import Graph;
import Settings as stg;
import matplotlib.pyplot as plt;

class Voronoi:
    class Cell:
        def __init__(self, originseedindex, vertices, neighborsindexes = None):
            self.originseed = originseedindex;
            self.vertices = vertices;

            if (neighborsindexes is None):
                self.neighbors = list();

            else:
                self.neighbors = neighborsindexes;

        def plot(self, LineColor = ProcessColors.DEFAULTLINECOLOR.value, VerticesColor = ProcessColors.INCORRECT.value, ColorCell = False, ShowVertices = False):
            PlotReferences = list();
            Arr = np.array(self.vertices);

            if (ColorCell):
                Fill = plt.fill(Arr[:, 0], Arr[:, 1]);
                PlotReferences.append(Fill);

            else:
                CopyCell = stg.deepcopy(self.vertices);
                CopyCell.append(CopyCell[0]);

                for i, Vertex in enumerate(CopyCell[:-1]):
                    NextVertex = CopyCell[i + 1];
                    t = np.linspace(-1, 0, 100);
                    r = np.vectorize(lambda t: (NextVertex[0] + t * (NextVertex[0] - Vertex[0]), NextVertex[1] + t * (NextVertex[1] - Vertex[1])));
                    (Line,) = plt.plot(r(t)[0], r(t)[1], color = LineColor);
                    PlotReferences.append(Line);

            if (ShowVertices):
                Scatter = plt.scatter(Arr[:, 0], Arr[:, 1], color = VerticesColor, marker = ".");
                PlotReferences.append(Scatter);

            return PlotReferences;

        def pointincell(self, point):
            Previous, i = 0, 0;

            while (i < len(self.vertices)):
                Current = stg.Utilities.crossproduct(self.vertices[i], self.vertices[(i + 1) % len(self.vertices)], point)[0];

                if (Previous * Current < 0):
                    return False;

                Previous = Current;
                i += 1;

            return True;

    def __init__(self, seeds):
        self.seeds = [tuple(seed) for seed in seeds];
        self.cells = list();
        self.indexes = {seed: i for i, seed in enumerate(self.seeds)};

    def __str__(self):
        NumberVertices = 0;

        for Cell in self.cells:
            NumberVertices += len(Cell.vertices);

        return f"Number of Sites/Seeds: {len(self.seeds)}\nNumber of Vertices: {NumberVertices}";

    def plot(self, Title = "", LineColor = ProcessColors.DEFAULTLINECOLOR.value, PointColor = ProcessColors.DEFAULTPOINTCOLOR.value, VerticesColor = ProcessColors.INCORRECT.value, ColorCells = False, ShowVertices = False, SkipClear = False, SkipShow = False, PauseInterval = 5):
        PlotReferences = list();

        if (not SkipClear):
            plt.clf();

        PointCloud = np.array(self.seeds);
        MinX, MaxX = min(PointCloud[:, 0]), max(PointCloud[:, 0]);
        MinY, MaxY = min(PointCloud[:, 1]), max(PointCloud[:, 1]);
        PaddingX, PaddingY = 0.2 * abs(MaxX - MinX), 0.2 * abs(MaxY - MinY);

        if (PaddingX > 100.0):
            PaddingX = 99.0;

        if (PaddingY > 100.0):
            PaddingY = 99.0;

        plt.xlim(MinX - PaddingX, MaxX + PaddingX);
        plt.ylim(MinY - PaddingY, MaxY + PaddingY);
        plt.title(Title);

        for Cell in self.cells:
            CellRef = Cell.plot(LineColor = LineColor, VerticesColor = VerticesColor, ColorCell = ColorCells, ShowVertices = ShowVertices);
            PlotReferences.append(CellRef);

        Scatter = plt.scatter(PointCloud[:, 0], PointCloud[:, 1], color = PointColor, marker = ".");
        PlotReferences.append(Scatter);

        if (not SkipShow):
            plt.show(block = False);
            plt.pause(PauseInterval);

        return PlotReferences;

    def findclosestseed(self, point):
        MinDist, ClosestSeed = np.inf, list();

        for Seed in self.seeds:
            CurrentDist = hypot(point[0] - Seed[0], point[1] - Seed[1]);

            if (CurrentDist < MinDist):
                MinDist = CurrentDist;
                ClosestSeed = Seed;

        return ClosestSeed;

    def incrementalmethod(self, ColorCells = False, ShowProcess = False):
        def createboundingbox(PointCloud):
            Arr = np.array(PointCloud);
            Padding = 100;
            MinX, MaxX = min(Arr[:, 0]), max(Arr[:, 0]);
            MinY, MaxY = min(Arr[:, 1]), max(Arr[:, 1]);
            BoundingBox = [(MinX - Padding, MaxY + Padding), (MaxX + Padding, MaxY + Padding), (MaxX + Padding, MinY - Padding), (MinX - Padding, MinY - Padding)];
            return BoundingBox;

        def perpendicularbisector(Seed1, Seed2):
            MidPoint = ((Seed1[0] + Seed2[0]) / 2, (Seed1[1] + Seed2[1]) / 2);
            Direction = (Seed1[0] - Seed2[0], Seed1[1] - Seed2[1]);
            return lambda t: (MidPoint[0] + (-1) * t * Direction[1], MidPoint[1] + t * Direction[0]);

        def findintersections(Bisector, Cell):
            IntersecPoints, Edges = list(), list();
            Point1, Point2 = Bisector(0), Bisector(1);
            i = 0;

            while (i < len(Cell)):
                Point3, Point4 = Cell[i], Cell[(i + 1) % len(Cell)];
                A = np.array([[Point4[0] - Point3[0], Point1[0] - Point2[0]], [Point4[1] - Point3[1], Point1[1] - Point2[1]]]);
                b = np.array([Point1[0] - Point3[0], Point1[1] - Point3[1]]);

                if (det(A) == 0):
                    continue;

                Parameters = solve(A, b);
                i += 1;

                if (np.isclose(Parameters[0], 1)):
                    Parameters[0] = 1;

                elif (np.isclose(Parameters[0], 0)):
                    Parameters[0] = 0;

                if (Parameters[0] < 0 or Parameters[0] > 1):
                    continue;

                Line = lambda t: (Point3[0] + t * (Point4[0] - Point3[0]), Point3[1] + t * (Point4[1] - Point3[1]));
                IntersecPoints.append(Line(Parameters[0]));
                Edges.append([Point3, Point4]);

            return [IntersecPoints, Edges];

        def cutcellbybisector(Bisector , Cell):
            IntersecPoints, Edges = findintersections(Bisector, Cell);
            Cell.insert(Cell.index(Edges[0][0]) + 1, IntersecPoints[0]);
            Cell.insert(Cell.index(Edges[1][0]) + 1, IntersecPoints[1]);
            Indexes = [Cell.index(IntersecPoints[0]), Cell.index(IntersecPoints[1])];
            NewCell1, NewCell2, i = list(), list(), max(Indexes);

            while (Cell[i] != Cell[min(Indexes)]):
                NewCell1.append(Cell[i]);
                i = (i + 1) % len(Cell);

            NewCell1.append(Cell[min(Indexes)]);
            i = min(Indexes);

            while (Cell[i] != Cell[max(Indexes)]):
                NewCell2.append(Cell[i]);
                i = (i + 1) % len(Cell);

            NewCell2.append(Cell[max(Indexes)]);
            return [NewCell1, NewCell2];

        PlotSpeed = 0.02 if (len(self.seeds) > 30) else (0.1);
        PlotInfo = len(self.seeds);
        BoundingBox = createboundingbox(self.seeds);
        self.cells = list();

        if (ShowProcess):
            self.plot(Title = f"Generating Cell For Each Point (1/{PlotInfo})", SkipShow = True);

        for i, Point1 in enumerate(list(self.seeds)):
            Cell = Voronoi.Cell(self.indexes[Point1], list.copy(BoundingBox));
            PlotLine, CellReferences, SelectedPoints = None, None, None;

            if (ShowProcess):
                SelectedPoints = plt.scatter([Point1[0]], [Point1[1]], color = ProcessColors.POINTSELECTED.value);

            for Point2 in list(self.seeds):
                if (Point1 == Point2):
                    continue;

                if (ShowProcess):
                    (PlotLine,) = plt.plot([Point1[0], Point2[0]], [Point1[1], Point2[1]], color = ProcessColors.INCORRECT.value);

                Bisector = perpendicularbisector(Point1, Point2);
                IntersecPoints = findintersections(Bisector, Cell.vertices)[0];

                if (len(IntersecPoints) == 2):
                    Cell1, Cell2 = cutcellbybisector(Bisector, Cell.vertices);

                    if (Voronoi.Cell.pointincell(Voronoi.Cell(Point1, Cell1), Point1)):
                        Cell.vertices = Cell1;

                    else:
                        Cell.vertices = Cell2;

                    if (ShowProcess):
                        PlotPoint1, PlotPoint2 = Bisector(-20), Bisector(20);
                        (BisectorLine,) = plt.plot([PlotPoint1[0], PlotPoint2[0]], [PlotPoint1[1], PlotPoint2[1]], color = "gray", linestyle = "dashed");
                        PlotLine.set_color(ProcessColors.CORRECT.value);
                        CellReferences = Cell.plot(LineColor = ProcessColors.PROCESSING.value);
                        plt.pause(PlotSpeed);
                        PlotLine.remove();
                        BisectorLine.remove();

                        for Ref in CellReferences:
                            Ref.remove();

                elif (ShowProcess):
                    CellReferences = Cell.plot(LineColor = ProcessColors.PROCESSING.value);
                    plt.pause(PlotSpeed / 2.0);
                    PlotLine.remove();

                    for Ref in CellReferences:
                        Ref.remove();

            self.cells.append(Cell);

            if (ShowProcess):
                plt.title(f"Generating Cell For Each Point ({i + 2}/{PlotInfo})");
                SelectedPoints.remove();
                Cell.plot(ColorCell = ColorCells);

        if (ShowProcess):
            self.plot(Title = "Voronoi Diagram (Incremental Algorithm)", ShowVertices = True, ColorCells = ColorCells);

        i = 0;

        while (i < len(self.cells)):
            CurrentCell = self.cells[i];
            j = i + 1;

            while (j < len(self.cells)):
                NextCell = self.cells[j];
                Bisector = perpendicularbisector(self.seeds[CurrentCell.originseed], self.seeds[NextCell.originseed]);
                Intersections = findintersections(Bisector, CurrentCell.vertices)[0];

                if (len(Intersections) >= 1):
                    CurrentCell.neighbors.append(NextCell.originseed);
                    NextCell.neighbors.append(CurrentCell.originseed);

                j += 1;

            i += 1;

        return {self.seeds[Cell.originseed]: list.copy(Cell.vertices) for Cell in self.cells};

    def dualgraph(self, ShowProcess = False):
        PlotSpeed = 0.06 if (len(self.seeds) > 30) else (0.6);
        DualGraph = None;
        EdgeList = list();

        if (ShowProcess):
            self.plot(Title = "Generating Dual Graph", LineColor = "gray", SkipShow = True);

        for Cell in self.cells:
            OriginSeed = self.seeds[Cell.originseed];

            for Neighbor in Cell.neighbors:
                Edge = [OriginSeed, self.seeds[Neighbor]];
                Edge.sort();

                if (tuple(Edge) not in EdgeList):
                    EdgeList.append(tuple(Edge));

                    if (ShowProcess):
                        Scatter = plt.scatter([OriginSeed[0]], [OriginSeed[1]], color = ProcessColors.POINTSELECTED.value);
                        (Line,) = plt.plot([OriginSeed[0], self.seeds[Neighbor][0]], [OriginSeed[1], self.seeds[Neighbor][1]], color = ProcessColors.CORRECT.value);
                        plt.pause(PlotSpeed);
                        Line.set_color("black");
                        Scatter.remove();

        DualGraph = Graph(self.seeds, EdgeList);

        if (ShowProcess):
            DualGraph.plot(Title = "Dual Graph (With Voronoi Diagram)", SkipClear = True);
            DualGraph.plot(Title = "Dual Graph (Without Voronoi Diagram)");

        return DualGraph;