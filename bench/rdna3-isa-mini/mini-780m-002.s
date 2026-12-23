// Kernel HSA gfx1103. Quatre work-items écrivent chacun un marqueur de 32 bits.
.text
// Aligne le point d’entrée sur 256 octets.
.p2align 8
.globl store_marker
.type store_marker,@function
store_marker:
// Corps de kernel gfx1103 en wave32.
// Entrée HSA : s[0:1] pointe vers un argument qui contient uint32_t *out.
// Lancer un seul groupe de quatre work-items. out contient quatre mots.

s_load_b64 s[2:3], s[0:1], 0
s_waitcnt lgkmcnt(0)

// Construire out + 4 * lane avec le masque initial.
v_mbcnt_lo_u32_b32 v3, -1, 0
v_lshlrev_b32 v3, 2, v3
v_mov_b32 v0, s2
v_mov_b32 v1, s3
v_add_co_u32 v0, vcc_lo, v0, v3
v_add_co_ci_u32 v1, vcc_lo, v1, 0, vcc_lo

// Initialiser le marqueur de toutes les lanes actives.
v_mov_b32 v2, 0x11111111

// Sauver EXEC et garder les bits 0 et 2.
s_and_saveexec_b32 s4, 0x5
v_mov_b32 v2, 0x22222222

// Réactiver les quatre lanes avant le store.
s_mov_b32 exec_lo, s4
global_store_b32 v[0:1], v2, off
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
    // Registres utilisés par le kernel, v0 à v3 et s0 à s4.
    .amdhsa_next_free_vgpr 4
    .amdhsa_next_free_sgpr 5
    // Sélectionne le mode wave32. Le lancement active quatre lanes.
    .amdhsa_wavefront_size32 1
.end_amdhsa_kernel
