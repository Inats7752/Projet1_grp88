import numpy as np
import matplotlib.pyplot as plt

# DONEES __________________

m = 1.5			# masse du dispositif (kg)
dep = 0.8		# distance où démarre dispositif
l = 16    		# la longeur de la corde
mu = 0.5    	# coefficient de frottement (àajuster)

d = 15	    	# distance horizontale entre les foyers de l'elipse
h1 = 5	    	# hauteur de P1 (m)
h2 = 4	    	# hauteur de P2 (m)

g = 9.81    	# accélération de la gravité (m/s²)


# CALCUL DU REPÈRE (u, v) __________________

delta_h = h2 - h1				# différence de hauteur entre P1 et P2
f = np.sqrt(d**2 + delta_h**2)	# distance entre P1 et P2
a = l/2							# grand axe focal a
b = np.sqrt(a**2-(f/2)**2)		# courbure du cable (petit axe focal b)
alpha = np.arctan(delta_h / d)	# angles de la pente (pour passer de xy à uv)



# LA SIMULATION (EULER) __________________

end = 50.0					# temps de simulation (s)
dt = 0.001					# pas de temps (s)
t = np.arange(0, end, dt)	# permet d'aller du temps 0 à end avec des pas de dt

u = np.empty_like(t)		# création d'un tableau vide de la bonne taille (en fonction de t) pour acceuillir les valeurs pour le graph de la position
du = np.empty_like(t)		# création d'un tableau vide de la bonne taille (en fonction de t) pour acceuillir les valeurs pour le graph de la vitesse
ddu = np.empty_like(t)		# création d'un tableau vide de la bonne taille (en fonction de t) pour acceuillir les valeurs pour le graph de l'accélération

u[0] = (-f/2) + dep		# position foyer = position max à laquelle le dispositif peut commencer
du[0] = 0		# vitesse de départ 0


# BOUCLE DE RÉSOLUTION __________________

for i in range(len(t) - 1):
    u_val = u[i]	# position en u au xième temps
    
    if abs(u_val) >= a:
        u_val = 0.999 * a * np.sign(u_val)

    racine = np.sqrt(1 - (u_val/a)**2)		# racine qu'on retrouve dans la formule de l'élipse dans uv et dans ses dérivées
    v_prime = (b * u_val) / (a**2 * racine)	# dérivée de la formule de l'élipse dans uv
    v_seconde = b / (a**2 * racine**3)		# dérivée secondee de la formule de l'élipse dans uv
    
    # 3 formules de la métode d'Euler -------
        # Formule de l'accélération (ü) dans le repaire uv divisée en 3 parties distinctes pour l'écrire plus clairement
    term_gravity = g * (-np.sin(alpha) - v_prime * np.cos(alpha)) / (1 + v_prime**2)
    term_friction = (mu / m) * du[i]
    term_centripetal = (v_prime * v_seconde * du[i]**2) / (1 + v_prime**2)
    
    ddu[i] = term_gravity - term_friction - term_centripetal	# la formule en elle-même (formule de l'accélération dans le repère uv)
    
    du[i+1] = du[i] + ddu[i] * dt	# formule u̇i+1
    u[i+1]  = u[i] + du[i] * dt		# formule üi+1

ddu[-1] = ddu[-2] # ligne pour régler le soucis de la dernière valeur de l'accélération qui est pas calculée


# CONVERSION DU REPÈRE (u,v) VERS (x,y) __________________

v = -b * np.sqrt(np.clip(1 - (u/a)**2, 0, None))	# formule de l'elipse dans uv | on met np.clip(valeur, min, max) pour éviter les valeurs négatives --> met None parce qu'on a pas de max
x0 = d / 2			# centre du repère
y0 = (h1 + h2) / 2

# rotations des axes uv pour corespondre à xy
x = x0 + u * np.cos(alpha) - v * np.sin(alpha)
y = y0 + u * np.sin(alpha) + v * np.cos(alpha)

# RECUPERE DONNEES TESTS EXPERIMENTAUX ___________________
def tracker():
    ttests, xtests, ytests, vtests, tvtests = [], [], [], [], []

    with open("données.txt", "r") as d:
        next(d)
        for ligne in d:
            if not ligne.strip():
                continue
            elements = ligne.strip().split(",")
            
            t_val = float(elements[0])
            ttests.append(t_val)
            xtests.append(float(elements[1]))
            ytests.append(float(elements[2]))
            
            if elements[3] != "":
                vtests.append(float(elements[3]))
                tvtests.append(t_val)
                
    return ttests, xtests, ytests, vtests, tvtests

ttests, xtests, ytests, vtests, tvtests = tracker()

# MODIF : conversion du repère Tracker -> repère de la simulation
# (hypothèse : origine de Tracker en P2, axe x orienté vers P1)
xtests = [d - xv for xv in xtests]
ytests = [h2 + yv for yv in ytests]

# MODIF : le temps des mesures repart de 0
t0 = ttests[0]
ttests  = [tv - t0 for tv in ttests]
tvtests = [tv - t0 for tv in tvtests]

# GRAPHIQUES __________________

plt.figure(figsize=(10, 8))

# Graph: Trajectoire dans l'espace (y en fonction de x) --------------

plt.subplot(221)	# 1er chiffre = nombre de graphiques en vertical | 2ème = nombre de graphiques en horizontal | 3ème = position du graphique

plt.title("Trajectoire du téléphérique")
plt.xlabel("Position  x [m]")
plt.ylabel("Hauteur y [m]")
plt.plot(x, y, label="Trajectoire dispositif", color='blue')
plt.plot(xtests, ytests, label="Tracker", color='red')

plt.plot([0, d], [h1, h2], 'r--', label="Distance P1-P2")		#affiche la droite en pointillés entre P1 et P2
plt.scatter([0, d], [h1, h2], color='black')					# affiche 2 points non reliés
plt.text(0, h1+0.025, 'P1', fontweight='bold')					# nom des points
plt.text(d, h2+0.025, 'P2', fontweight='bold')


plt.grid(True)
plt.legend()

# Graph : Position en fonction du temps --------------

plt.subplot(222)

plt.title("Position au cours du temps")
plt.xlabel("Temps t [s]")
plt.ylabel("Position x [m]")

plt.plot(t, x, label="Position x(t)", color='green')
plt.plot(ttests, xtests, label="Tracker", color='red')

plt.grid(True)
plt.legend()

# Graph : Vitesse en fonction du temps --------------

plt.subplot(223)

plt.title("Vitesse au cours du temps")
plt.xlabel("Temps t [s]")
plt.ylabel("Vitesse v [m/s]")

plt.plot(t, du, label="Vitesse (du/dt)", color='orange')
plt.plot(tvtests, vtests, label="Tracker", color='red')

plt.grid(True)
plt.legend()

# Graph : Energie --------------

vx = np.gradient(x, dt)		# dérivée temporelle de x et y
vy = np.gradient(y, dt)
v_carre = vx**2 + vy**2

Epg = m*g*(y - np.min(y))	# formule de l'énergie potentielle gravifique (- l'énergie en surplus dû à la hauteur du dispositif)
Ec = m*v_carre/2			# formule de l'énergie cinétique
Et = Ec + Epg

plt.subplot(224)

plt.title("Energie au cours du temps")
plt.xlabel("Temps t [s]")
plt.ylabel("Energie E [J]")

plt.plot(t, Epg, label="Energie potentielle gravifique", color='mediumpurple')
plt.plot(t, Ec, label="Energie cinétique", color='royalblue')
plt.plot(t, Et, label="Energie totale", color='deeppink')

plt.grid(True)
plt.legend()

# AFFICHAGE FINAL __________________

plt.tight_layout()	# rajoute des marges pour éviter que les graphiques ne se chevauchent
plt.show()	#affiche le résultat