"""
🎮 SIMULACIÓN DE SPEED DATING CON PYGAME
Integración de Árbol de Decisión + Reglas Apriori

Componentes:
- Grid con agentes (hombres y mujeres)
- Movimiento aleatorio
- Detección de encuentros
- Predicción de match con Árbol de Decisión
- Ajuste de probabilidad con reglas Apriori
- Panel lateral con métricas en tiempo real
"""

import pygame
import random
import numpy as np
import pickle
import pandas as pd
from collections import defaultdict

# Configuración de Pygame
pygame.init()

# Constantes
WINDOW_WIDTH = 1400
WINDOW_HEIGHT = 800
GRID_WIDTH = 900
PANEL_WIDTH = WINDOW_WIDTH - GRID_WIDTH

# Colores
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
BLUE = (100, 150, 255)
PINK = (255, 150, 200)
GREEN = (100, 255, 100)
RED = (255, 100, 100)
GRAY = (200, 200, 200)
LIGHT_GRAY = (240, 240, 240)

# Configuración de agentes
NUM_AGENTS = 40  # 20 hombres + 20 mujeres
AGENT_RADIUS = 8
SPEED = 2
INTERACTION_DISTANCE = 30

class Agent:
    """Clase que representa a un participante del speed dating"""
    
    def __init__(self, gender, stats):
        self.gender = gender  # 0 = mujer, 1 = hombre
        self.x = random.randint(AGENT_RADIUS, GRID_WIDTH - AGENT_RADIUS)
        self.y = random.randint(AGENT_RADIUS, WINDOW_HEIGHT - AGENT_RADIUS)
        self.vx = random.choice([-SPEED, SPEED])
        self.vy = random.choice([-SPEED, SPEED])
        
        # Atributos del agente (basados en estadísticas del dataset)
        self.age = max(18, min(70, np.random.normal(stats['age_mean'], stats['age_std'])))
        self.attr = max(0, min(1, np.random.normal(stats['attr_mean'], stats['attr_std'])))
        self.sinc = max(0, min(1, np.random.normal(stats['sinc_mean'], stats['sinc_std'])))
        self.intel = max(0, min(1, np.random.normal(stats['intel_mean'], stats['intel_std'])))
        self.fun = max(0, min(1, np.random.normal(stats['fun_mean'], stats['fun_std'])))
        self.amb = max(0, min(1, np.random.normal(stats['amb_mean'], stats['amb_std'])))
        self.shar = random.uniform(0, 1)
        
        # Estado
        self.matched = False
        self.match_partner = None
        self.interactions = 0
        self.cooldown = 0
        
    def move(self):
        """Mover el agente y rebotar en los bordes"""
        if self.matched:
            return  # Los agentes emparejados no se mueven
            
        self.x += self.vx
        self.y += self.vy
        
        # Rebotar en bordes
        if self.x <= AGENT_RADIUS or self.x >= GRID_WIDTH - AGENT_RADIUS:
            self.vx = -self.vx
        if self.y <= AGENT_RADIUS or self.y >= WINDOW_HEIGHT - AGENT_RADIUS:
            self.vy = -self.vy
            
        # Reducir cooldown
        if self.cooldown > 0:
            self.cooldown -= 1
    
    def distance_to(self, other):
        """Calcular distancia a otro agente"""
        return np.sqrt((self.x - other.x)**2 + (self.y - other.y)**2)
    
    def get_features(self, other):
        """Obtener features para predicción"""
        # Simular evaluación mutua
        like = (other.attr + other.fun) / 2 + random.uniform(-0.1, 0.1)
        prob = (other.attr + other.intel + other.fun) / 3 + random.uniform(-0.1, 0.1)
        
        features = {
            'attr': other.attr,
            'sinc': other.sinc,
            'intel': other.intel,
            'fun': other.fun,
            'amb': other.amb,
            'shar': other.shar,
            'like': max(0, min(1, like)),
            'prob': max(0, min(1, prob)),
            'age': self.age,
            'gender': self.gender
        }
        
        # Features derivados
        features['diff_attr'] = self.attr - other.attr
        features['diff_fun'] = self.fun - other.fun
        features['avg_rating'] = (other.attr + other.sinc + other.intel + other.fun + other.amb + other.shar) / 6
        features['expectation_gap'] = features['prob'] - features['like']
        
        return features
    
    def draw(self, screen):
        """Dibujar el agente"""
        color = PINK if self.gender == 0 else BLUE
        if self.matched:
            color = GREEN
        
        pygame.draw.circle(screen, color, (int(self.x), int(self.y)), AGENT_RADIUS)
        
        # Dibujar borde si está en cooldown
        if self.cooldown > 0:
            pygame.draw.circle(screen, RED, (int(self.x), int(self.y)), AGENT_RADIUS + 3, 2)


class Simulation:
    """Clase principal de la simulación"""
    
    def __init__(self):
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption("Speed Dating Simulation - Apriori + Decision Tree")
        self.clock = pygame.time.Clock()
        self.font_small = pygame.font.Font(None, 20)
        self.font_medium = pygame.font.Font(None, 24)
        self.font_large = pygame.font.Font(None, 32)
        
        # Cargar modelos
        self.load_models()
        
        # Crear agentes
        self.agents = []
        for i in range(NUM_AGENTS // 2):
            self.agents.append(Agent(0, self.stats))  # Mujer
            self.agents.append(Agent(1, self.stats))  # Hombre
        
        # Métricas
        self.total_encounters = 0
        self.total_matches = 0
        self.male_matched = 0
        self.female_matched = 0
        self.active_rules = []
        self.last_interaction = None
        
        self.running = True
        
    def load_models(self):
        """Cargar modelos y reglas"""
        try:
            with open('decision_tree_model.pkl', 'rb') as f:
                self.dt_model = pickle.load(f)
            print("✅ Árbol de Decisión cargado")
            
            with open('feature_names.pkl', 'rb') as f:
                self.feature_names = pickle.load(f)
            print("✅ Nombres de features cargados")
            
            with open('dataset_stats.pkl', 'rb') as f:
                self.stats = pickle.load(f)
            print("✅ Estadísticas cargadas")
            
            # Cargar reglas Apriori (opcional)
            try:
                self.apriori_rules = pd.read_csv('apriori_rules.csv')
                print("✅ Reglas Apriori cargadas")
            except:
                self.apriori_rules = None
                print("⚠️ Reglas Apriori no disponibles")
                
        except Exception as e:
            print(f"❌ Error cargando modelos: {e}")
            print("⚠️ Ejecuta primero el notebook para generar los modelos")
            pygame.quit()
            exit()
    
    def predict_match(self, agent1, agent2):
        """Predecir match usando Árbol de Decisión + Apriori"""
        # Obtener features
        features = agent1.get_features(agent2)
        
        # Preparar vector de features en el orden correcto
        X = []
        for feat in self.feature_names:
            X.append(features.get(feat, 0))
        X = np.array(X).reshape(1, -1)
        
        # Predicción del árbol
        prob_tree = self.dt_model.predict_proba(X)[0][1]
        
        # Ajustar con reglas Apriori
        prob_final = prob_tree
        active_rules = []
        
        if self.apriori_rules is not None:
            # Verificar si se cumplen reglas Apriori
            bonus = 0
            
            # Regla: Alta diversión + Alto atractivo
            if features['fun'] > 0.6 and features['attr'] > 0.6:
                bonus += 0.15
                active_rules.append("fun_Alto + attr_Alto → +15%")
            
            # Regla: Alto like + Alta probabilidad
            if features['like'] > 0.65 and features['prob'] > 0.65:
                bonus += 0.20
                active_rules.append("like_Alto + prob_Alto → +20%")
            
            # Regla: Alta inteligencia + Alta sinceridad
            if features['intel'] > 0.6 and features['sinc'] > 0.6:
                bonus += 0.10
                active_rules.append("intel_Alto + sinc_Alto → +10%")
            
            prob_final = min(1.0, prob_tree + bonus)
        
        # Guardar información para mostrar
        self.last_interaction = {
            'agent1': agent1,
            'agent2': agent2,
            'features': features,
            'prob_tree': prob_tree,
            'prob_final': prob_final,
            'active_rules': active_rules
        }
        
        return prob_final, active_rules
    
    def check_interactions(self):
        """Verificar interacciones entre agentes"""
        for i, agent1 in enumerate(self.agents):
            if agent1.matched or agent1.cooldown > 0:
                continue
                
            for agent2 in self.agents[i+1:]:
                if agent2.matched or agent2.cooldown > 0:
                    continue
                
                # Solo interacciones entre géneros opuestos
                if agent1.gender == agent2.gender:
                    continue
                
                # Verificar distancia
                if agent1.distance_to(agent2) < INTERACTION_DISTANCE:
                    self.total_encounters += 1
                    agent1.interactions += 1
                    agent2.interactions += 1
                    
                    # Predecir match
                    prob, rules = self.predict_match(agent1, agent2)
                    
                    # Decidir match
                    if random.random() < prob:
                        agent1.matched = True
                        agent2.matched = True
                        agent1.match_partner = agent2
                        agent2.match_partner = agent1
                        self.total_matches += 1
                        
                        if agent1.gender == 0:
                            self.female_matched += 1
                            self.male_matched += 1
                        else:
                            self.male_matched += 1
                            self.female_matched += 1
                    else:
                        # Cooldown para no volver a interactuar inmediatamente
                        agent1.cooldown = 60
                        agent2.cooldown = 60
    
    def draw_panel(self):
        """Dibujar panel lateral con información"""
        panel_x = GRID_WIDTH
        
        # Fondo del panel
        pygame.draw.rect(self.screen, LIGHT_GRAY, (panel_x, 0, PANEL_WIDTH, WINDOW_HEIGHT))
        pygame.draw.line(self.screen, BLACK, (panel_x, 0), (panel_x, WINDOW_HEIGHT), 2)
        
        y_offset = 20
        
        # Título
        title = self.font_large.render("MÉTRICAS", True, BLACK)
        self.screen.blit(title, (panel_x + 20, y_offset))
        y_offset += 50
        
        # Métricas principales
        metrics = [
            f"Encuentros: {self.total_encounters}",
            f"Matches: {self.total_matches}",
            f"Tasa Match: {(self.total_matches/max(1,self.total_encounters)*100):.1f}%",
            "",
            f"♀ Emparejadas: {self.female_matched}/{NUM_AGENTS//2}",
            f"♂ Emparejados: {self.male_matched}/{NUM_AGENTS//2}",
        ]
        
        for metric in metrics:
            text = self.font_medium.render(metric, True, BLACK)
            self.screen.blit(text, (panel_x + 20, y_offset))
            y_offset += 30
        
        # Última interacción
        if self.last_interaction:
            y_offset += 20
            pygame.draw.line(self.screen, BLACK, (panel_x + 20, y_offset), 
                           (WINDOW_WIDTH - 20, y_offset), 1)
            y_offset += 20
            
            title = self.font_medium.render("ÚLTIMA INTERACCIÓN", True, BLACK)
            self.screen.blit(title, (panel_x + 20, y_offset))
            y_offset += 35
            
            info = self.last_interaction
            
            # Mostrar atributos comparados
            attrs = [
                f"Atractivo: {info['features']['attr']:.2f}",
                f"Diversión: {info['features']['fun']:.2f}",
                f"Inteligencia: {info['features']['intel']:.2f}",
                f"Like: {info['features']['like']:.2f}",
                f"Prob: {info['features']['prob']:.2f}",
            ]
            
            for attr in attrs:
                text = self.font_small.render(attr, True, BLACK)
                self.screen.blit(text, (panel_x + 25, y_offset))
                y_offset += 22
            
            y_offset += 10
            
            # Probabilidades
            prob_tree_text = f"Árbol: {info['prob_tree']*100:.1f}%"
            prob_final_text = f"Final: {info['prob_final']*100:.1f}%"
            
            color_tree = RED if info['prob_tree'] < 0.5 else GREEN
            color_final = RED if info['prob_final'] < 0.5 else GREEN
            
            text1 = self.font_small.render(prob_tree_text, True, color_tree)
            text2 = self.font_small.render(prob_final_text, True, color_final)
            self.screen.blit(text1, (panel_x + 25, y_offset))
            y_offset += 22
            self.screen.blit(text2, (panel_x + 25, y_offset))
            y_offset += 30
            
            # Reglas activas
            if info['active_rules']:
                title = self.font_small.render("Reglas Apriori:", True, BLUE)
                self.screen.blit(title, (panel_x + 25, y_offset))
                y_offset += 25
                
                for rule in info['active_rules'][:3]:  # Máximo 3 reglas
                    text = self.font_small.render(f"• {rule}", True, BLACK)
                    self.screen.blit(text, (panel_x + 30, y_offset))
                    y_offset += 20
        
        # Leyenda
        y_offset = WINDOW_HEIGHT - 120
        pygame.draw.line(self.screen, BLACK, (panel_x + 20, y_offset), 
                        (WINDOW_WIDTH - 20, y_offset), 1)
        y_offset += 15
        
        legend_title = self.font_medium.render("LEYENDA", True, BLACK)
        self.screen.blit(legend_title, (panel_x + 20, y_offset))
        y_offset += 30
        
        # Círculos de leyenda
        pygame.draw.circle(self.screen, PINK, (panel_x + 40, y_offset), 8)
        text = self.font_small.render("Mujer", True, BLACK)
        self.screen.blit(text, (panel_x + 60, y_offset - 8))
        y_offset += 25
        
        pygame.draw.circle(self.screen, BLUE, (panel_x + 40, y_offset), 8)
        text = self.font_small.render("Hombre", True, BLACK)
        self.screen.blit(text, (panel_x + 60, y_offset - 8))
        y_offset += 25
        
        pygame.draw.circle(self.screen, GREEN, (panel_x + 40, y_offset), 8)
        text = self.font_small.render("Match", True, BLACK)
        self.screen.blit(text, (panel_x + 60, y_offset - 8))
    
    def run(self):
        """Loop principal de la simulación"""
        while self.running:
            # Eventos
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        self.running = False
                    elif event.key == pygame.K_r:
                        # Reset
                        self.__init__()
            
            # Actualizar
            for agent in self.agents:
                agent.move()
            
            self.check_interactions()
            
            # Dibujar
            self.screen.fill(WHITE)
            
            # Dibujar grid
            pygame.draw.line(self.screen, BLACK, (GRID_WIDTH, 0), (GRID_WIDTH, WINDOW_HEIGHT), 3)
            
            # Dibujar agentes
            for agent in self.agents:
                agent.draw(self.screen)
            
            # Dibujar líneas entre matches
            for agent in self.agents:
                if agent.matched and agent.match_partner:
                    pygame.draw.line(self.screen, GREEN, 
                                   (int(agent.x), int(agent.y)),
                                   (int(agent.match_partner.x), int(agent.match_partner.y)), 2)
            
            # Dibujar panel
            self.draw_panel()
            
            # Actualizar pantalla
            pygame.display.flip()
            self.clock.tick(60)
        
        pygame.quit()


def main():
    """Función principal"""
    print("="*80)
    print("🎮 INICIANDO SIMULACIÓN DE SPEED DATING")
    print("="*80)
    print("\nControles:")
    print("  ESC - Salir")
    print("  R - Reiniciar simulación")
    print("\n" + "="*80)
    
    sim = Simulation()
    sim.run()


if __name__ == "__main__":
    main()
