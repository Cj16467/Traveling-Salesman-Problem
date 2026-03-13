import networkx as nx  # Library for creating and manipulating graphs
import random  # Library for generating random numbers
import numpy as np  # Library for numerical operations (though not used in this script)
import matplotlib.pyplot as plt  # Library for plotting graphs

# ---------------------------
# Graph and TSP Helper Functions
# ---------------------------

def create_complete_graph(n, weight_range=(10, 100)):
    """Create a complete graph with n nodes and assign random weights to edges."""
    G = nx.complete_graph(n)  # Creates a complete graph (fully connected)
    
    # Assign random weights to each edge in the graph
    for u, v in G.edges():
        G[u][v]['weight'] = random.randint(*weight_range)
    
    return G  # Return the weighted complete graph

def route_length(G, route):
    """Compute the total weight (length) of a cyclic route."""
    total = 0  # Initialize total route length
    
    # Iterate through each node in the route and sum the edge weights
    for i in range(len(route)):
        u = route[i]  # Current node
        v = route[(i + 1) % len(route)]  # Next node (wraps around for cyclic path)
        total += G[u][v]['weight']  # Add the weight of the edge to total
    
    return total  # Return the total route length

# ---------------------------
# Genetic Algorithm Components
# ---------------------------

def init_population(nodes, pop_size):
    """Generate an initial population of random permutations (routes)."""
    population = []  # List to store the generated individuals
    
    for _ in range(pop_size):
        individual = nodes.copy()  # Copy the list of nodes
        random.shuffle(individual)  # Randomly shuffle to create a unique route
        population.append(individual)  # Add individual to population
    
    return population  # Return the initial population

def fitness(G, individual):
    """Calculate fitness as the inverse of the route length."""
    dist = route_length(G, individual)  # Compute route length
    return 1 / dist  # Higher fitness corresponds to shorter route length

def tournament_selection(population, fitnesses, k=3):
    """Select one parent using tournament selection."""
    # Randomly choose k individuals from the population
    competitors = random.sample(list(zip(population, fitnesses)), k)
    
    # Sort by fitness in descending order (higher fitness is better)
    competitors.sort(key=lambda x: x[1], reverse=True)
    
    return competitors[0][0]  # Return the individual with the highest fitness

def order_crossover(parent1, parent2):
    """
    Order crossover (OX): 
    1. Randomly choose a segment from parent1.
    2. Copy it into the child.
    3. Fill the remaining genes from parent2 in order.
    """
    size = len(parent1)  # Get the number of cities in the route
    
    # Select two random crossover points and sort them
    start, end = sorted(random.sample(range(size), 2))
    
    child = [None] * size  # Initialize child with empty slots
    
    # Copy a segment from parent1 into the child
    child[start:end] = parent1[start:end]
    
    pos = end  # Start filling after the copied segment
    
    # Fill the remaining positions from parent2, ensuring no duplicate cities
    for gene in parent2[end:] + parent2[:end]:  # Iterate through parent2 in order
        if gene not in child:  # Only add if the city is not already in child
            if pos >= size:
                pos = 0  # Wrap around if reaching the end of the list
            child[pos] = gene  # Place the gene in the next available position
            pos += 1
    
    return child  # Return the generated child

def swap_mutation(individual, mutation_rate):
    """Swap two random genes (cities) with a probability equal to mutation_rate."""
    mutant = individual.copy()  # Make a copy of the individual
    
    if random.random() < mutation_rate:  # Apply mutation with probability mutation_rate
        i, j = random.sample(range(len(mutant)), 2)  # Select two random positions
        mutant[i], mutant[j] = mutant[j], mutant[i]  # Swap the cities
    
    return mutant  # Return the mutated individual

# ---------------------------
# Main Genetic Algorithm Function
# ---------------------------

def genetic_algorithm_tsp(G, pop_size=100, generations=500, mutation_rate=0.1, tournament_k=3):
    """Runs a genetic algorithm to solve the TSP problem on graph G."""
    
    nodes = list(G.nodes())  # Get the list of cities (nodes)
    population = init_population(nodes, pop_size)  # Initialize the population
    best_distance_history = []  # Store best route length for each generation
    best_individual = None  # Track the best solution found
    best_fit_overall = -1  # Track the best fitness value
    
    for gen in range(generations):
        # Evaluate fitness for current population
        fitnesses = [fitness(G, ind) for ind in population]
        
        # Identify the best individual in the current generation
        max_fit = max(fitnesses)  # Get max fitness
        idx = fitnesses.index(max_fit)  # Find index of the best individual
        
        # Update the global best solution if a new best is found
        if max_fit > best_fit_overall:
            best_fit_overall = max_fit
            best_individual = population[idx]
        
        best_distance_history.append(route_length(G, best_individual))  # Track best distance
        
        new_population = []
        # Elitism: keep the best individual from the current generation
        new_population.append(best_individual)
        
        # Create new offspring until the population is full
        while len(new_population) < pop_size:
            parent1 = tournament_selection(population, fitnesses, k=tournament_k)  # Select parent 1
            parent2 = tournament_selection(population, fitnesses, k=tournament_k)  # Select parent 2
            child = order_crossover(parent1, parent2)  # Perform crossover
            child = swap_mutation(child, mutation_rate)  # Apply mutation
            new_population.append(child)  # Add child to new population
        
        population = new_population  # Replace old population with new generation

    return best_individual, best_distance_history  # Return best route and distance history

# ---------------------------
# Run the Algorithm and Plot Results
# ---------------------------

if __name__ == "__main__":
    # Create a complete graph with 10 nodes (cities)
    G = create_complete_graph(10, weight_range=(10, 100))
   
    # Run the genetic algorithm with specified parameters
    best_route, history = genetic_algorithm_tsp(G,
                                                pop_size=50,
                                                generations=300,
                                                mutation_rate=0.2,
                                                tournament_k=3)
   
    print("Best route found:", best_route)  # Display the best route
    print("Route length:", route_length(G, best_route))  # Display its length
   
    # Plot the best route length over generations
    plt.figure(figsize=(8, 4))
    plt.plot(history, label="Best route length")
    plt.xlabel("Generation")
    plt.ylabel("Route Length")
    plt.title("Evolution of Best TSP Route Length")
    plt.legend()
    plt.grid(True)
    plt.show()
   
    # Visualize the best route on the graph
    pos = nx.spring_layout(G, seed=42)  # Layout for visualization
    route_edges = [(best_route[i], best_route[(i+1) % len(best_route)]) for i in range(len(best_route))]
    
    plt.figure(figsize=(6, 6))
    nx.draw(G, pos, with_labels=True, node_color='lightblue', node_size=500)  # Draw the graph
    nx.draw_networkx_edges(G, pos, edgelist=route_edges, edge_color='red', width=2)  # Highlight the best route
    plt.title("Best TSP Route Found by GA")
    plt.show()
