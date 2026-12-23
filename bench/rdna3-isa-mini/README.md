# Assembleur RDNA 3 sur mini

Le 21 décembre 2026, sur mini (Debian 13, Linux 7.3.4+deb13-amd64),
`rocminfo` a identifié la Radeon 780M du Ryzen 9 7940HS comme
`gfx1103`, avec 12 CU et des wavefronts de 32 lanes. La topologie KFD
déclare 24 SIMD, deux SIMD par CU et 64 Kio de LDS.

Le lanceur C soumet un seul work-item via une file HSA. Le kernel assembleur
lit l'adresse de sortie dans ses arguments et écrit `0x1234abcd` avec
`global_store_b32`. L'hôte initialise la sortie à zéro et la vérifie après
le signal de fin. Les cinq exécutions consécutives ont donné le même résultat.

```text
GPU: gfx1103
GPU store: 0x1234abcd (expected 0x1234abcd)
```

Ce test valide l'exécution native et la visibilité de l'écriture côté CPU.
Il ne mesure ni latence ni débit.

## Reproduction sur mini

Dans un répertoire temporaire contenant `store.s` et `run.c`, avec
Clang et LLD 19. Les paquets HSA sont extraits localement sans installation
système. Version testée de HSA Runtime sur Debian, 6.1.2-3.

```sh
apt download libhsa-runtime64-1 libhsa-runtime-dev libhsakmt1 rocminfo
for package in ./*.deb; do dpkg-deb -x "$package" sys; done
lib="$PWD/sys/usr/lib/x86_64-linux-gnu"
export LD_LIBRARY_PATH="$lib"
sys/usr/bin/rocminfo
clang -target amdgcn-amd-amdhsa -mcpu=gfx1103 -c store.s -o store.o
ld.lld -shared store.o -o store.hsaco
clang -Wall -Wextra -Werror -I sys/usr/include run.c \
  -L "$lib" -Wl,-rpath-link,"$lib" -lhsa-runtime64 -o run
timeout 10 ./run
```
