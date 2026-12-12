import numpy as np
import matplotlib.pyplot as plt #biblioteca para gráficos
import matplotlib.animation as animation
import math
import random 

def codificar_patron(text): 
    '''
    codifica un texto (que contiene un patrón) convirtiéndolo en un array de ceros y unos y devuelve el tamaño 
    del array
    '''
    text = """

    """

    # Eliminar espacios en blanco al inicio y al final
    text = text.strip()

    # Dividir el texto en líneas
    lines = text.split("\n")

    # Convertir cada línea en una lista de caracteres y luego a enteros
    array_2d = np.array([[int(char) for char in line] for line in lines])

    # Imprimir el array de NumPy
    print(array_2d)
    dimensiones = array_2d.shape
    print('Las dimensiones del patrón son:', dimensiones)


def patrones_random(N,P=2):
    #establezco patrones_random aleatorios: 
    #P = 2
    valores = [0, 1] #valores que pueden tomar los elementos de s[]
    gi = np.random.choice(valores, size=(N,P)) #cada variable de s es una neurona que dispara (s=1) o no (s=0)
    #gi = np.random.randint(0,2,size=(N,P))
    return gi

def patrones_ordenados(N,P=2):
    gi = np.zeros((N,P))
    gi[:,0]=1

def prob(T,th,J,s,i):
    suma = 0
    suma = np.sum(J[i,:]*s)
    dE = (1/2)*(-1)**(s[i]+1) * suma + th[i]*(1-2*s[i])
    p= min(1, np.exp(-dE/T) )
    return p,dE

def graficar_data(data):
    plt.imshow(data, cmap='winter', interpolation='nearest', vmin=-1, vmax=1)
    plt.title(f'Evolución de las neuronas T={T}')
    plt.show()

def solapamiento(s,gi,a,N,P): 
    M_aux1 = np.zeros((N,P))
    for mu in range (0,P):
        M_aux1[:,mu] = (gi[:,mu]-a)*(s[:]-a)
    M = (1/( a*(1-a)*N ))*np.sum(M_aux1,axis=0) #array unidimensional. Devuelve la magnetización de los P patrones para un tiempo k
    return M

global data,T
n = 90
N = n**2 #número de neuronas. Para poder hacer luego una representacion matricial analoga al la hecha en el problema obligatorio, tomaré un numero N cuya raiz cuadrada sea entera
P = 30 #número de patrones a recordar
    #(1) Cálculos previos al algoritmo de Metrópolis: cálculo s[N], patrones gi[N][P], J[N][N], theta[N]
    #(1.1) Cálculo s[]
valores = [0, 1] #valores que pueden tomar los elementos de s[]
s = np.random.choice(valores, size=(N)) #cada variable de s es una neurona que dispara (s=1) o no (s=0)
    #(1.2) Cálculo gi[][]. Pueden ser patrones aleatorios (calculados con "patrones_random()") u ordenados
gi = patrones_random(N,P) #gi: array de dimensión (N,P) que contiene P patrones aleatorios de N elementos
    #(1.3) Cálculo J[][]: matriz de pesos sinápticos: representa J(i,j) representa el estado de sinapsis entre neuronas. Interviene el Hamiltoniano
a = np.mean(gi)  #a = (1/(P*N))*np.sum(gi) 

J = np.zeros((N,N))
J_aux = np.zeros((N,N,P))

#producto externo: np.outer(a,b) (para multiplicar gi*gi)
for mu in range (P):
    J_aux[:,:,mu] = np.outer(gi[:,mu]-a , gi[:,mu]-a) 

J = (1/(a*(1-a)*N))*np.sum(J_aux, axis=2)
#Igualo elementos diagonales a 0: 
d = np.arange(N)
J[d,d] = 0


    #(1.4) Cálculo theta[]
th = np.zeros(N) #array theta
# Calculamos theta como la suma de los elementos de cada columna de omega
th = (1/2)*np.sum(J,axis=1)

    #(2) Algoritmo de Metrópolis

h=100000 #numero de pasos que insertaré en el bucle
T = 0.0005 #temperatura
b = 1/T #b=1/kT=1/T(reescalando de manera que k=1)

data = np.zeros((2,N)) #guardo el estado de las neuronas inicial y final para compararlos
M = np.zeros((h,P))

data[0,:] = s

for k in range(0,h):
    print(k)
    # (1) elegir un punto al azar de la red
    i = np.random.randint(0,N)
    # (2) evaluar p
    p,dE = prob(T,th,J,s,i)
   # (3) generar xi y comparar con p
    xi= random.random()
    if xi < p: 
        s[i] = np.abs(s[i]-1) #si es 1 cambia a 0 y si es 0 cambia a 1
    
    #s0 = s[1:N+1, 1:N+1]  

    M[k,:] = np.abs(solapamiento(s,gi,a,N,P))  #Matriz bidimensional (h,P)

data[1,:] = s

'''#GRAFICO DEL ESTADO DE LAS NEURONAS en el momento final
for k in range(0,2):
    #convierto el array unidimensional s en una matriz bidimensional
    s2d = data[k,:].reshape(n,n)

    # Crear una matriz de colores del mismo tamaño que la matriz m
    colors = np.zeros((s2d.shape[0], s2d.shape[1], 3))

    # Configurar colores:
    # Azul (0, 0, 1) para ceros en m
    # Blanco (1, 1, 1) para unos en m
    for i in range(s2d.shape[0]):
        for j in range(s2d.shape[1]):
            if s2d[i, j] == 1:
                colors[i, j] = [0, 0, 1]  # Azul
            elif s2d[i, j] == 0:
                colors[i, j] = [1, 1, 1]  # Blanco

    # Mostrar la matriz de colores usando matplotlib
    plt.imshow(colors, interpolation='nearest')
    plt.title('Representación del estado de las neuronas')
    plt.axis('off')  # Ocultar ejes
    plt.show()'''

'''#GRAFICO DE LOS PATRONES
for mu in range(0,P):
    #convierto el array unidimensional s en una matriz bidimensional
    s2d = gi[:,mu].reshape(n,n)

    # Crear una matriz de colores del mismo tamaño que la matriz m
    colors = np.zeros((s2d.shape[0], s2d.shape[1], 3))

    # Configurar colores:
    # Azul (0, 0, 1) para ceros en m
    # Blanco (1, 1, 1) para unos en m
    for i in range(s2d.shape[0]):
        for j in range(s2d.shape[1]):
            if s2d[i, j] == 1:
                colors[i, j] = [0, 0, 1]  # Azul
            elif s2d[i, j] == 0:
                colors[i, j] = [1, 1, 1]  # Blanco

    # Mostrar la matriz de colores usando matplotlib
    plt.imshow(colors, interpolation='nearest')
    plt.title(f'Representación de los patrón $\mu$={mu}')
    plt.axis('off')  # Ocultar ejes
    plt.show()'''

#gráfico del solapamiento en función del tiempo: 
# configuración del gráfico
plt.xlabel('Pasos')
plt.ylabel('Solapamiento')
plt.title(f'Solapamiento en función del tiempo para T={T}, P={P}')
for mu in range(0,P):
    plt.plot(M[:,mu], linestyle='-', color=plt.cm.plasma(mu/P), label=f'Patrón $\mu$={mu}')

plt.show()
