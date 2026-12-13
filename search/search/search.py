# search.py
# ---------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


"""
In search.py, you will implement generic search algorithms which are called by
Pacman agents (in searchAgents.py).
"""

import util

class SearchProblem:
    """
    This class outlines the structure of a search problem, but doesn't implement
    any of the methods (in object-oriented terminology: an abstract class).

    You do not need to change anything in this class, ever.
    """

    def getStartState(self):
        """
        Returns the start state for the search problem.
        """
        util.raiseNotDefined()

    def isGoalState(self, state):
        """
          state: Search state

        Returns True if and only if the state is a valid goal state.
        """
        util.raiseNotDefined()

    def getSuccessors(self, state):
        """
          state: Search state

        For a given state, this should return a list of triples, (successor,
        action, stepCost), where 'successor' is a successor to the current
        state, 'action' is the action required to get there, and 'stepCost' is
        the incremental cost of expanding to that successor.
        """
        util.raiseNotDefined()

    def getCostOfActions(self, actions):
        """
         actions: A list of actions to take

        This method returns the total cost of a particular sequence of actions.
        The sequence must be composed of legal moves.
        """
        util.raiseNotDefined()


def tinyMazeSearch(problem):
    """
    Returns a sequence of moves that solves tinyMaze.  For any other maze, the
    sequence of moves will be incorrect, so only use this for tinyMaze.
    """
    from game import Directions
    s = Directions.SOUTH
    w = Directions.WEST
    return  [s, s, w, s, w, w, s, w]

def depthFirstSearch(problem: SearchProblem):
    """
    Search the deepest nodes in the search tree first.

    Your search algorithm needs to return a list of actions that reaches the
    goal. Make sure to implement a graph search algorithm.

    To get started, you might want to try some of these simple commands to
    understand the search problem that is being passed in:

    print("Start:", problem.getStartState())
    print("Is the start a goal?", problem.isGoalState(problem.getStartState()))
    print("Start's successors:", problem.getSuccessors(problem.getStartState()))
    """
    # Tìm kiếm theo chiều sâu (DFS - Graph Search) sử dụng ngăn xếp LIFO (Stack).
    # Mỗi phần tử trong frontier là cặp (trạng_thái, danh_sách_hành_động).
    frontier = util.Stack()
    frontier.push((problem.getStartState(), []))
    visited = set()

    while not frontier.isEmpty():
        state, actions = frontier.pop()

        # Kiểm tra đích ngay khi lấy trạng thái ra khỏi frontier
        if problem.isGoalState(state):
            return actions

        # Chỉ mở rộng các trạng thái chưa từng được duyệt để tránh lặp vô hạn
        if state not in visited:
            visited.add(state)
            for nextState, action, _ in problem.getSuccessors(state):
                if nextState not in visited:
                    frontier.push((nextState, actions + [action]))

    return []

def breadthFirstSearch(problem: SearchProblem):
    """Search the shallowest nodes in the search tree first."""
    # Tìm kiếm theo chiều rộng (BFS - Graph Search) sử dụng hàng đợi FIFO (Queue).
    # Mở rộng các nút theo từng tầng độ sâu, đảm bảo tìm được đường đi ít bước nhất.
    frontier = util.Queue()
    frontier.push((problem.getStartState(), []))
    visited = set()

    while not frontier.isEmpty():
        state, actions = frontier.pop()

        # Kiểm tra đích khi lấy ra khỏi hàng đợi
        if problem.isGoalState(state):
            return actions

        # Đánh dấu đã thăm và đưa các nút kề chưa thăm vào cuối hàng đợi
        if state not in visited:
            visited.add(state)
            for nextState, action, _ in problem.getSuccessors(state):
                if nextState not in visited:
                    frontier.push((nextState, actions + [action]))

    return []

def uniformCostSearch(problem: SearchProblem):
    """Search the node of least total cost first."""
    # Tìm kiếm theo chi phí đồng nhất (UCS - Dijkstra) sử dụng hàng đợi ưu tiên (PriorityQueue).
    # Luôn mở rộng trạng thái có tổng chi phí tích lũy g(n) nhỏ nhất trước.
    frontier = util.PriorityQueue()
    frontier.push((problem.getStartState(), [], 0), 0)
    visited = set()

    while not frontier.isEmpty():
        state, actions, totalCost = frontier.pop()

        # Bỏ qua nếu trạng thái đã được mở rộng trước đó với chi phí tối ưu hơn
        if state in visited:
            continue

        # Kiểm tra đích khi pop để đảm bảo đường đi tìm được là tối ưu về chi phí
        if problem.isGoalState(state):
            return actions

        visited.add(state)
        for nextState, action, stepCost in problem.getSuccessors(state):
            if nextState not in visited:
                newCost = totalCost + stepCost
                frontier.push((nextState, actions + [action], newCost), newCost)

    return []

def nullHeuristic(state, problem=None):
    """
    A heuristic function estimates the cost from the current state to the nearest
    goal in the provided SearchProblem.  This heuristic is trivial.
    """
    return 0

def aStarSearch(problem: SearchProblem, heuristic=nullHeuristic):
    """Search the node that has the lowest combined cost and heuristic first."""
    # Tìm kiếm A* (Graph Search) sử dụng hàng đợi ưu tiên theo f(n) = g(n) + h(n),
    # trong đó g(n) là chi phí thực từ điểm xuất phát và h(n) là ước lượng heuristic đến đích.
    startState = problem.getStartState()
    frontier = util.PriorityQueue()
    frontier.push((startState, [], 0), heuristic(startState, problem))
    visited = set()

    while not frontier.isEmpty():
        state, actions, gCost = frontier.pop()

        # Với heuristic nhất quán (consistent), lần pop đầu tiên luôn có g(n) tối ưu
        if state in visited:
            continue

        # Kiểm tra đích khi pop khỏi hàng đợi ưu tiên
        if problem.isGoalState(state):
            return actions

        visited.add(state)
        for nextState, action, stepCost in problem.getSuccessors(state):
            if nextState not in visited:
                newG = gCost + stepCost
                fCost = newG + heuristic(nextState, problem)
                frontier.push((nextState, actions + [action], newG), fCost)

    return []


# Abbreviations
bfs = breadthFirstSearch
dfs = depthFirstSearch
astar = aStarSearch
ucs = uniformCostSearch
