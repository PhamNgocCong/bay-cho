# multiAgents.py
# --------------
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


from util import manhattanDistance
from game import Directions
import random, util

from game import Agent
from pacman import GameState

class ReflexAgent(Agent):
    """
    A reflex agent chooses an action at each choice point by examining
    its alternatives via a state evaluation function.

    The code below is provided as a guide.  You are welcome to change
    it in any way you see fit, so long as you don't touch our method
    headers.
    """


    def getAction(self, gameState: GameState):
        """
        You do not need to change this method, but you're welcome to.

        getAction chooses among the best options according to the evaluation function.

        Just like in the previous project, getAction takes a GameState and returns
        some Directions.X for some X in the set {NORTH, SOUTH, WEST, EAST, STOP}
        """
        # Collect legal moves and successor states
        legalMoves = gameState.getLegalActions()

        # Choose one of the best actions
        scores = [self.evaluationFunction(gameState, action) for action in legalMoves]
        bestScore = max(scores)
        bestIndices = [index for index in range(len(scores)) if scores[index] == bestScore]
        chosenIndex = random.choice(bestIndices) # Pick randomly among the best

        "Add more of your code here if you want to"

        return legalMoves[chosenIndex]

    def evaluationFunction(self, currentGameState: GameState, action):
        """
        Design a better evaluation function here.

        The evaluation function takes in the current and proposed successor
        GameStates (pacman.py) and returns a number, where higher numbers are better.

        The code below extracts some useful information from the state, like the
        remaining food (newFood) and Pacman position after moving (newPos).
        newScaredTimes holds the number of moves that each ghost will remain
        scared because of Pacman having eaten a power pellet.

        Print out these variables to see what you're getting, then combine them
        to create a masterful evaluation function.
        """
        # Useful information you can extract from a GameState (pacman.py)
        successorGameState = currentGameState.generatePacmanSuccessor(action)
        newPos = successorGameState.getPacmanPosition()
        newFood = successorGameState.getFood()
        newGhostStates = successorGameState.getGhostStates()
        newScaredTimes = [ghostState.scaredTimer for ghostState in newGhostStates]

        # Ưu tiên tuyệt đối nếu hành động giúp thắng ngay lập tức
        if successorGameState.isWin():
            return float('inf')

        # Bắt đầu từ điểm số hiện tại của trạng thái kế tiếp
        score = successorGameState.getScore()

        # Phạt nhẹ hành động đứng yên để Pac-Man di chuyển chủ động hơn
        if action == Directions.STOP:
            score -= 10.0

        # Tính lực hút theo nghịch đảo khoảng cách Manhattan tới hạt thức ăn gần nhất
        foodList = newFood.asList()
        if foodList:
            minFoodDist = min(manhattanDistance(newPos, food) for food in foodList)
            score += 10.0 / (minFoodDist + 1.0)

        # Đánh giá tương tác với từng con ma (săn ma hoảng sợ, tránh xa ma thường)
        for ghostState, scaredTime in zip(newGhostStates, newScaredTimes):
            ghostDist = manhattanDistance(newPos, ghostState.getPosition())
            if scaredTime > 0:
                # Nếu ma đang hoảng sợ và đủ thời gian đuổi kịp thì ưu tiên săn ma
                if scaredTime > ghostDist:
                    score += 100.0 / (ghostDist + 1.0)
            else:
                # Nếu ma thường quá gần thì phạt cực nặng để tránh bị ăn
                if ghostDist <= 1:
                    score -= 10000.0
                elif ghostDist == 2:
                    score -= 20.0

        return score

def scoreEvaluationFunction(currentGameState: GameState):
    """
    This default evaluation function just returns the score of the state.
    The score is the same one displayed in the Pacman GUI.

    This evaluation function is meant for use with adversarial search agents
    (not reflex agents).
    """
    return currentGameState.getScore()

class MultiAgentSearchAgent(Agent):
    """
    This class provides some common elements to all of your
    multi-agent searchers.  Any methods defined here will be available
    to the MinimaxPacmanAgent, AlphaBetaPacmanAgent & ExpectimaxPacmanAgent.

    You *do not* need to make any changes here, but you can if you want to
    add functionality to all your adversarial search agents.  Please do not
    remove anything, however.

    Note: this is an abstract class: one that should not be instantiated.  It's
    only partially specified, and designed to be extended.  Agent (game.py)
    is another abstract class.
    """

    def __init__(self, evalFn = 'scoreEvaluationFunction', depth = '2'):
        self.index = 0 # Pacman is always agent index 0
        self.evaluationFunction = util.lookup(evalFn, globals())
        self.depth = int(depth)

class MinimaxAgent(MultiAgentSearchAgent):
    """
    Your minimax agent (question 2)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the minimax action from the current gameState using self.depth
        and self.evaluationFunction.

        Here are some method calls that might be useful when implementing minimax.

        gameState.getLegalActions(agentIndex):
        Returns a list of legal actions for an agent
        agentIndex=0 means Pacman, ghosts are >= 1

        gameState.generateSuccessor(agentIndex, action):
        Returns the successor game state after an agent takes an action

        gameState.getNumAgents():
        Returns the total number of agents in the game

        gameState.isWin():
        Returns whether or not the game state is a winning state

        gameState.isLose():
        Returns whether or not the game state is a losing state
        """
        numAgents = gameState.getNumAgents()

        def minimax(state: GameState, depth: int, agentIndex: int):
            # Điều kiện dừng: trạng thái thắng/thua hoặc đã duyệt đủ self.depth ply
            if state.isWin() or state.isLose() or depth == self.depth:
                return self.evaluationFunction(state), None

            legalActions = state.getLegalActions(agentIndex)
            if not legalActions:
                return self.evaluationFunction(state), None

            # Chuyển sang tác tử tiếp theo; chỉ tăng depth khi quay về Pac-Man (hết 1 ply)
            nextAgent = (agentIndex + 1) % numAgents
            nextDepth = depth + 1 if nextAgent == 0 else depth

            if agentIndex == 0:
                # Lượt Pac-Man (nút MAX): chọn hành động tối đa hóa giá trị Minimax
                bestVal = float('-inf')
                bestAction = None
                for action in legalActions:
                    successor = state.generateSuccessor(agentIndex, action)
                    val, _ = minimax(successor, nextDepth, nextAgent)
                    if val > bestVal:
                        bestVal = val
                        bestAction = action
                return bestVal, bestAction
            else:
                # Lượt Ma (nút MIN): chọn hành động tối thiểu hóa giá trị Minimax
                bestVal = float('inf')
                bestAction = None
                for action in legalActions:
                    successor = state.generateSuccessor(agentIndex, action)
                    val, _ = minimax(successor, nextDepth, nextAgent)
                    if val < bestVal:
                        bestVal = val
                        bestAction = action
                return bestVal, bestAction

        _, action = minimax(gameState, 0, 0)
        return action

class AlphaBetaAgent(MultiAgentSearchAgent):
    """
    Your minimax agent with alpha-beta pruning (question 3)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the minimax action using self.depth and self.evaluationFunction
        """
        numAgents = gameState.getNumAgents()

        def alphabeta(state: GameState, depth: int, agentIndex: int, alpha: float, beta: float):
            # Điều kiện dừng: trạng thái thắng/thua hoặc đã duyệt đủ self.depth ply
            if state.isWin() or state.isLose() or depth == self.depth:
                return self.evaluationFunction(state), None

            legalActions = state.getLegalActions(agentIndex)
            if not legalActions:
                return self.evaluationFunction(state), None

            # Chuyển lượt nhiều tác tử: chỉ tăng depth sau khi tất cả ma đã đi xong
            nextAgent = (agentIndex + 1) % numAgents
            nextDepth = depth + 1 if nextAgent == 0 else depth

            if agentIndex == 0:
                # Nút MAX (Pac-Man): cập nhật alpha và chỉ cắt tỉa khi v > beta (không cắt khi bằng nhau)
                v = float('-inf')
                bestAction = None
                for action in legalActions:
                    # Sinh trạng thái kế tiếp trực tiếp trong vòng lặp để không gọi generateSuccessor thừa
                    successor = state.generateSuccessor(agentIndex, action)
                    val, _ = alphabeta(successor, nextDepth, nextAgent, alpha, beta)
                    if val > v:
                        v = val
                        bestAction = action
                    if v > beta:
                        return v, bestAction
                    alpha = max(alpha, v)
                return v, bestAction
            else:
                # Nút MIN (Ma): cập nhật beta và chỉ cắt tỉa khi v < alpha (không cắt khi bằng nhau)
                v = float('inf')
                bestAction = None
                for action in legalActions:
                    successor = state.generateSuccessor(agentIndex, action)
                    val, _ = alphabeta(successor, nextDepth, nextAgent, alpha, beta)
                    if val < v:
                        v = val
                        bestAction = action
                    if v < alpha:
                        return v, bestAction
                    beta = min(beta, v)
                return v, bestAction

        _, action = alphabeta(gameState, 0, 0, float('-inf'), float('inf'))
        return action

class ExpectimaxAgent(MultiAgentSearchAgent):
    """
      Your expectimax agent (question 4)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the expectimax action using self.depth and self.evaluationFunction

        All ghosts should be modeled as choosing uniformly at random from their
        legal moves.
        """
        numAgents = gameState.getNumAgents()

        def expectimax(state: GameState, depth: int, agentIndex: int):
            # Điều kiện dừng: trạng thái kết thúc hoặc đã duyệt đủ self.depth ply
            if state.isWin() or state.isLose() or depth == self.depth:
                return self.evaluationFunction(state), None

            legalActions = state.getLegalActions(agentIndex)
            if not legalActions:
                return self.evaluationFunction(state), None

            # Chuyển lượt nhiều tác tử: tăng depth khi hoàn tất lượt của mọi con ma
            nextAgent = (agentIndex + 1) % numAgents
            nextDepth = depth + 1 if nextAgent == 0 else depth

            if agentIndex == 0:
                # Lượt Pac-Man (nút MAX): chọn hành động có giá trị kỳ vọng cao nhất
                bestVal = float('-inf')
                bestAction = None
                for action in legalActions:
                    successor = state.generateSuccessor(agentIndex, action)
                    val, _ = expectimax(successor, nextDepth, nextAgent)
                    if val > bestVal:
                        bestVal = val
                        bestAction = action
                return bestVal, bestAction
            else:
                # Lượt Ma (nút CHANCE): giả sử ma chọn đều ngẫu nhiên giữa các bước hợp lệ
                totalVal = 0.0
                for action in legalActions:
                    successor = state.generateSuccessor(agentIndex, action)
                    val, _ = expectimax(successor, nextDepth, nextAgent)
                    totalVal += val
                expectedVal = totalVal / len(legalActions)
                return expectedVal, None

        _, action = expectimax(gameState, 0, 0)
        return action

def betterEvaluationFunction(currentGameState: GameState):
    """
    Your extreme ghost-hunting, pellet-nabbing, food-gobbling, unstoppable
    evaluation function (question 5).

    DESCRIPTION: Hàm đánh giá tuyến tính kết hợp điểm hiện tại của trò chơi,
    nghịch đảo khoảng cách Manhattan tới thức ăn gần nhất, số lượng thức ăn và
    viên năng lượng (capsule) còn lại, đồng thời xử lý riêng ma đang hoảng sợ
    (chủ động săn ma khi đủ thời gian) và ma thường (phạt mạnh khi áp sát).
    """
    # Xử lý ngay trạng thái kết thúc thắng / thua
    score = currentGameState.getScore()
    if currentGameState.isWin():
        return 1e6 + score
    if currentGameState.isLose():
        return -1e6 + score

    pos = currentGameState.getPacmanPosition()
    foodList = currentGameState.getFood().asList()
    capsules = currentGameState.getCapsules()
    ghostStates = currentGameState.getGhostStates()

    # 1. Thức ăn: thưởng theo nghịch đảo khoảng cách tới hạt gần nhất và phạt theo số hạt còn lại
    foodFeature = 0.0
    if foodList:
        minFoodDist = min(manhattanDistance(pos, food) for food in foodList)
        foodFeature += 10.0 / (minFoodDist + 1.0)
        foodFeature -= 4.0 * len(foodList)

    # 2. Viên năng lượng (capsule): phạt số capsule còn lại để khuyến khích ăn capsule săn ma
    capsuleFeature = -20.0 * len(capsules)
    hasActiveGhost = any(g.scaredTimer == 0 for g in ghostStates)
    if capsules and hasActiveGhost:
        minCapDist = min(manhattanDistance(pos, cap) for cap in capsules)
        capsuleFeature += 3.0 / (minCapDist + 1.0)

    # 3. Tương tác với ma: săn ma đang hoảng sợ (scaredTimer > dist), tránh xa ma thường
    ghostFeature = 0.0
    for ghost in ghostStates:
        dist = manhattanDistance(pos, ghost.getPosition())
        scaredTimer = ghost.scaredTimer
        if scaredTimer > 0:
            # Ma đang hoảng sợ: thưởng mạnh nếu còn đủ thời gian đuổi kịp để ăn +200 điểm
            if scaredTimer > dist:
                ghostFeature += 150.0 / (dist + 1.0)
        else:
            # Ma thường: phạt cực nặng khi quá sát để tránh va chạm
            if dist <= 1:
                ghostFeature -= 500.0
            elif dist == 2:
                ghostFeature -= 15.0
            else:
                ghostFeature -= 2.0 / dist

    return score + foodFeature + capsuleFeature + ghostFeature

# Abbreviation
better = betterEvaluationFunction
