import numpy as np
import matplotlib.pyplot as plt #biblioteca para gráficos
import matplotlib.animation as animation
import math
import random 

'''
¿como hacemos para que las neuronas recuerden los patrones? se hace que los mínimos de energía se encuentre en los patrones. Si el estado inicial 
del sistema es parecido a uno de los patrones pero con algo de ruido, el sistema debería tender a dicho patrón. Si creamos muchos patrones, 
creamos muchos mínimos y hace que estos sean mucho más relativos que si tenemos unos poquitos mínimos y es más dificil que el sistema tienda 
a uno de ellos, entonces aparecerán mezclas y puede ser que el sistema se quede atrapado en un estado que no es uno de los de equilibrio (uno de
los patrones)
'''

def neuronas_frame(frame):
    
    plt.imshow(data[frame*100, :], cmap='winter', interpolation='nearest', vmin=-1, vmax=1)
    
    plt.title(f'Evolución de las neuronas T={T} (frame = {frame*100})')
    
def gif_neuronas(data,h):
    
    # Create a new figure and axis
    fig, ax = plt.subplots()

    # Create the animation
    ani = animation.FuncAnimation(fig, neuronas_frame, frames=int(h/1000), interval=1)

    # Save the animation as a GIF file
    ani.save(f'neuronas_evolution_T={T}.gif', writer='pillow')
    
    plt.close(fig)
    print('Ya está tu gif un saludo')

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

    return gi

def codificar_patron(text): 
    '''
    codifica un texto (que contiene un patrón) convirtiéndolo en un array de ceros y unos y devuelve el tamaño 
    del array
    '''

    # Eliminar espacios en blanco al inicio y al final
    text = text.strip()

    # Dividir el texto en líneas
    lines = text.split("\n")

    # Convertir cada línea en una lista de caracteres y luego a enteros
    array_2d = np.array([[int(char) for char in line] for line in lines])

    return array_2d

    # Imprimir el array de NumPy
    #print(array_2d)
    #dimensiones = array_2d.shape
    #print('Las dimensiones del patrón son:', dimensiones)

def patron_pajaro(P=2):
    #primero voy a convertir las imágenes en una matriz bidimensional 
    pajaro_txt = """
111111111111111111111111111111111111111
111111111111111111111111111111111111111
111111111111111111111111111111111111111
111111111111111111111111111111111111111
111111111111111111111111111111111111111
111111111111111111111111111111111111111
111111111111111111111111111111111111111
111111111111111111111111111111111111111
111111111111111011111111111111111111111
111111111111110000011111111111111111111
111111111111111010111111111111111111111
111111111111111111111111111111111111111
111111111111111111111111111111111111111
111111111111111111001111111111111111111
111111111111111110010111100111111111111
111111111111111110010011000001111111111
111111111111111110000011000000111111111
111111111111111010001100000011111111111
111111111111111111001000000111111111111
111111111111111101100010011111111111111
111111111111111110110111111111111111111
111111111111111111000100111111111111111
111111111111111111010111011111111111111
111111111111111111111111111111111111111
111111111111111000000001111111111111111
111111111111111111111111111111111111111

"""
    jaula_txt = """
111111111111111111111111111111111111111
111111111111111111100111111111111111111
111111111111111111100111111111111111111
111111111111111110000011111111111111111
111111111111111000000000111111111111111
111111111111100000010001011111111111111
111111111111001001101110100111111111111
111111111111000010101000010011111111111
111111111110101100000010101001111111111
111111111111010101101010101100111111111
111111111101011101111011010100111111111
111111111110101101111111011111011111111
111111111010111111111111111010011111111
111111111011111111111101101111101111111
111111101101111111111101101101001111111
111111100111011111111101101101001111111
111111110111011011111111111111100111111
111111110111111011111111110111110111111
111111011011111011101111110110110111111
111111011011111011101111110110100111111
111111011011111011101111110110110111111
111111011011111011101111111110110111111
111111011010111011101110110110110111111
111111011010111011101110111111100111111
111111001011111011101110111111110111111
111111001011111011101110111111100111111
111111100011111011101110111010011111111
111111111000011011101110000001111111111
111111111111110000000000111111111111111
111111111111111111111111111111111111111

"""
   
    pajaro0 = codificar_patron(pajaro_txt) #dimensiones (26,39)
    jaula0 = codificar_patron(jaula_txt) #dimensiones (31,39)

    '''Voy a convertir las matrices en unas de dimensión 49, que es el numero superior con raíz entera más cercano
    '''
    N = 49
    pajaro2d = np.zeros((N,N))
    jaula2d = np.zeros((N,N))
    pajaro2d[0:26,0:39] = pajaro0
    jaula2d[0:30,0:39] = jaula0

    print('Figura 2d',pajaro2d, jaula2d)

    '''ahora voy a convertir las matrices en un array unidimensional para que el algoritmo pueda
    trabajar con ellas'''

    pajaro1d = pajaro2d.reshape(-1)
    jaula1d = jaula2d.reshape(-1)

    #defino la matriz gi de patrones con estos arrays
    gi = np.zeros((N*N,P))
    gi[:,0] = pajaro1d
    gi[:,1] = jaula1d
    print('Figuras 1d', gi)

    return gi



def prob(T,th,J,s,i):
    suma = 0
    suma = np.sum(J[i,:]*s)

    '''    
    for j in range (0,N):
        suma = suma + J[i,j]*s[j]
    '''
    dE = (-1)**(s[i]+1) * suma + th[i]*(1-2*s[i])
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

def graficar_neuronas():
    
    # Crear una matriz de colores del mismo tamaño que las matrices m y n
    colors = np.zeros((m.shape[0], m.shape[1], 3))

    # Configurar colores:
    # Azul (0, 0, 1) para ceros en m
    # Blanco (1, 1, 1) para unos en m
    # Rojo (1, 0, 0) para unos en n
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            if m[i, j] == 0:
                colors[i, j] = [0, 0, 1]  # Azul
            if m[i, j] == 1:
                colors[i, j] = [1, 1, 1]  # Blanco
            if n[i, j] == 1:
                colors[i, j] = [1, 0, 0]  # Rojo

    # Mostrar la imagen
    plt.imshow(colors, interpolation='nearest')
    plt.title("Representación gráfica de las matrices m y n")
    plt.show()

global data,T
n = 49
N = n**2 #número de neuronas. Para poder hacer luego una representacion matricial analoga al la hecha en el problema obligatorio, tomaré un numero N cuya raiz cuadrada sea entera
P = 2 #número de patrones a recordar
    #(1) Cálculos previos al algoritmo de Metrópolis: cálculo s[N], patrones gi[N][P], J[N][N], theta[N]
    #(1.1) Cálculo s[]
valores = [0, 1] #valores que pueden tomar los elementos de s[]
s = np.random.choice(valores, size=(N)) #cada variable de s es una neurona que dispara (s=1) o no (s=0)
    #(1.2) Cálculo gi[][]. Pueden ser patrones aleatorios (calculados con "patrones_random()") u ordenados
gi = patron_pajaro(P) #gi: array de dimensión (N,P) que contiene P patrones aleatorios de N elementos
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
T = 0.005 #temperatura

data = np.zeros((2,N)) #guardaré la matriz inicial y la final para compararlas
M = np.zeros(( int(h/10000) ,P))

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
    #data[k,:] = s 
    if k%10000 == 0:
        M[ int(k/10000) ,:] = np.abs(solapamiento(s,gi,a,N,P))  #Matriz bidimensional (h,P)

data[1,:] = s

#GRAFICO DEL ESTADO DE LAS NEURONAS en el momento final
for i in range(0,2):
    #convierto el array unidimensional s en una matriz bidimensional
    s2d = data[i,:].reshape(n,n)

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
    plt.show()

#GRÁFICO DEL SOLAPAMIENTO en función del tiempo: 
# configuración del gráfico
plt.xlabel('Tiempo/Pasos')
plt.ylabel('Solapamiento')
plt.title(f'Solapamiento en función del tiempo para T={T}')
for mu in range(0,P):
    plt.plot(M[:,mu], linestyle='-', color=plt.cm.plasma(mu/P), label=f'Patrón $\mu$={mu}')

plt.show()


