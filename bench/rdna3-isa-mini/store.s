// Kernel HSA gfx1103. Un seul work-item écrit un marqueur de 32 bits.
.text
// Aligne le point d’entrée sur 256 octets.
.p2align 8
.globl store_marker
.type store_marker,@function
store_marker:
    // Le descripteur demande le pointeur kernarg dans s[0:1].
    // Les huit premiers octets contiennent l’adresse de sortie.
    s_load_b64 s[2:3], s[0:1], 0x0
    // Attend la fin de la lecture scalaire avant de lire s[2:3].
    s_waitcnt lgkmcnt(0)
    // Copie les deux moitiés de l’adresse dans v[0:1],
    // la paire de VGPR utilisée par l’écriture globale.
    v_mov_b32 v0, s2
    v_mov_b32 v1, s3
    v_mov_b32 v2, 0x1234abcd
    // Écrit le marqueur de v2 à l’adresse 64 bits, sans base scalaire.
    global_store_b32 v[0:1], v2, off
    s_waitcnt vmcnt(0)
    // Sur RDNA 3, vscnt suit les écritures vectorielles. Attend
    // leur fin avant s_endpgm. Le paquet HSA demande une clôture
    // à portée système pour que le CPU puisse relire la valeur.
    s_waitcnt_vscnt null, 0
    s_endpgm
.size store_marker, .-store_marker

// Descripteur lu par le runtime HSA, aligné sur 64 octets.
.rodata
.p2align 6
.amdhsa_kernel store_marker
    // Un seul argument de huit octets, le pointeur de sortie.
    .amdhsa_kernarg_size 8
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    // Le kernel n’a pas besoin de connaître son groupe de travail.
    .amdhsa_system_sgpr_workgroup_id_x 0
    // Registres utilisés par le kernel, v0 à v2 et s0 à s3.
    .amdhsa_next_free_vgpr 3
    .amdhsa_next_free_sgpr 4
    // Sélectionne le mode wave32. Le lancement active une seule lane.
    .amdhsa_wavefront_size32 1
.end_amdhsa_kernel
