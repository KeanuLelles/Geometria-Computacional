from Settings import np, plt, hypot, ProcessColors;
import Settings as stg;
import matplotlib.pyplot as plt;

class Graph:
    class UnionFind:
        components = list();
        sizes = list();

        @staticmethod
        def initializestructure(vertices):
            Graph.UnionFind.components = list(range(len(vertices)));
            Graph.UnionFind.sizes = [1] * len(vertices);

        @staticmethod
        def find(node):
            if (Graph.UnionFind.components[node] != node):
                Graph.UnionFind.components[node] = Graph.UnionFind.find(Graph.UnionFind.components[node]);
                return Graph.UnionFind.components[node];

            else:
                return node;

        @staticmethod
        def union(node1, node2):
            node1 = Graph.UnionFind.find(node1);
            node2 = Graph.UnionFind.find(node2);

            if (node1 == node2):
                return;

            if (Graph.UnionFind.sizes[node1] < Graph.UnionFind.sizes[node2]):
                Graph.UnionFind.components[node2] = node1;
                Graph.UnionFind.sizes[node1] += Graph.UnionFind.sizes[node2];

            else:
                Graph.UnionFind.components[node1] = node2;
                Graph.UnionFind.sizes[node2] += Graph.UnionFind.sizes[node1];

    def __init__(self, vertices, edges):
        self.vertices = [tuple(vertex) for vertex in vertices];
        self.edges = [[hypot(edge[0][0] - edge[1][0], edge[0][1] - edge[1][1]), tuple(edge[0]), tuple(edge[1])] for edge in edges];
        self.MSTcost = 0.0;

    def __str__(self):
        return f"Number of Vertices: {len(self.vertices)}\nNumber of Edges: {len(self.edges)}\nMST Total Cost: {self.MSTcost}";

    def plot(self, Title = "", LineColor = ProcessColors.DEFAULTLINECOLOR.value, PointColor = ProcessColors.DEFAULTPOINTCOLOR.value, SkipClear = False, SkipShow = False, PauseInterval = 5):
        if (not SkipClear):
            plt.clf();

        PointCloud = np.array(self.vertices);
        plt.title(Title);
        plt.scatter(PointCloud[:, 0], PointCloud[:, 1], color = PointColor, marker = ".");
        CopyGraph = stg.deepcopy(self.edges);

        for Edge in CopyGraph:
            Point, NextPoint = Edge[1], Edge[2];
            t = np.linspace(-1, 0, 100);
            r = np.vectorize(lambda t: (NextPoint[0] + t * (NextPoint[0] - Point[0]), NextPoint[1] + t * (NextPoint[1] - Point[1])));
            plt.plot(r(t)[0], r(t)[1], color = LineColor);

        if (not SkipShow):
            plt.show(block = False);
            plt.pause(PauseInterval);

    def kruskal(self, ShowProcess = False, SimplifyShow = False):
        PlotSpeed = 0.2 if (len(self.vertices) > 30) else (0.6);
        PlotInfo = 1
        Edges = list.copy(self.edges);
        Edges.sort();
        VerToInd = {Vertex: i for i, Vertex in enumerate(self.vertices)};
        NumTrees = len(self.vertices);
        self.UnionFind.initializestructure(self.vertices);
        TotalCost, MST = 0, list();

        if (ShowProcess):
            MSTGraph = Graph(self.vertices, MST);
            MSTGraph.plot(SkipShow = True);

        while (NumTrees > 1):
            MinWeight, MinEdge = Edges[0][0], [Edges[0][1], Edges[0][2]];
            Root1, Root2 = self.UnionFind.find(VerToInd[MinEdge[0]]), self.UnionFind.find(VerToInd[MinEdge[1]]);
            Edges.pop(0);

            if (ShowProcess and not SimplifyShow):
                plt.title(f"Generating Minimum Spanning Tree ({PlotInfo} Edges Checked)");
                Scatter = plt.scatter([MinEdge[0][0], MinEdge[1][0]], [MinEdge[0][1], MinEdge[1][1]], color = ProcessColors.POINTSELECTED.value);
                (PlotNextEdge,) = plt.plot([MinEdge[0][0], MinEdge[1][0]], [MinEdge[0][1], MinEdge[1][1]], color = ProcessColors.PROCESSING.value);
                plt.pause(PlotSpeed);
                PlotNextEdge.remove();
                Scatter.remove();

            PlotInfo += 1;

            if (Root1 == Root2):
                continue;

            self.UnionFind.union(Root1, Root2);
            MST.append(MinEdge);
            TotalCost += MinWeight;
            NumTrees -= 1;

            if (ShowProcess):
                if (not SimplifyShow):
                    (Line,) = plt.plot([MinEdge[0][0], MinEdge[1][0]], [MinEdge[0][1], MinEdge[1][1]], marker = "o", color = ProcessColors.CORRECT.value);
                    plt.pause(PlotSpeed);
                    Line.remove();

                MSTGraph = Graph(self.vertices, MST);
                MSTGraph.plot(Title = f"Generating Minimum Spanning Tree ({PlotInfo} Edges Checked)", SkipShow = True);
                plt.pause(PlotSpeed / 10.0);

        MSTGraph = Graph(self.vertices, MST);
        MSTGraph.MSTcost = TotalCost;

        if (ShowProcess):
            MSTGraph.plot(Title = "Minimum Spanning Tree (Kruskal's algorithm)");

        return MSTGraph;