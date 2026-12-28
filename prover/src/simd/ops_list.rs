// The operations, and the arithmetic of kernels.rs built from them, on three
// vectors of words. The test modules of avx512.rs and model.rs include this
// list to define one function per entry, and tests.rs to compare them.
on_words! {
    t_load = |a, _b, _c| a;
    t_splat = |a, _b, _c| splat(lane0(a));
    t_splat2 = |a, b, _c| splat2(lane0(a), lane0(b));
    t_add = |a, b, _c| add(a, b);
    t_sub = |a, b, _c| sub(a, b);
    t_and = |a, b, _c| and(a, b);
    t_min = |a, b, _c| min(a, b);
    t_max = |a, b, _c| max(a, b);
    t_shr8 = |a, _b, _c| shr::<8>(a);
    t_shr12 = |a, _b, _c| shr::<12>(a);
    t_shr32 = |a, _b, _c| shr::<32>(a);
    t_shr40 = |a, _b, _c| shr::<40>(a);
    t_shr52 = |a, _b, _c| shr::<52>(a);
    t_shl8 = |a, _b, _c| shl::<8>(a);
    t_shl52 = |a, _b, _c| shl::<52>(a);
    t_lt = |a, b, _c| splat(lt(a, b) as u64);
    t_add_if = |a, b, c| add_if(a, lt(b, c), b);
    t_sub_if = |a, b, c| sub_if(a, lt(b, c), b);
    t_mul32 = |a, b, _c| mul32(a, b);
    t_lo52 = |a, b, c| lo52(a, b, c);
    t_hi52 = |a, b, c| hi52(a, b, c);
    t_join32 = |a, b, _c| join32(a, b);
    t_perm = |a, b, _c| perm(a, b);
    t_perm2 = |a, b, c| perm2(a, b, c);
    t_quad0 = |a, _b, _c| quad::<0>(a);
    t_quad1 = |a, _b, _c| quad::<1>(a);
    t_quad2 = |a, _b, _c| quad::<2>(a);
    t_quad3 = |a, _b, _c| quad::<3>(a);
    t_even = |a, b, _c| even(a, b);
    t_odd = |a, b, _c| odd(a, b);
    t_pairs02 = |a, b, _c| pairs02(a, b);
    t_pairs13 = |a, b, _c| pairs13(a, b);
    t_lows = |a, b, _c| lows(a, b);
    t_highs = |a, b, _c| highs(a, b);
    t_canon = |a, _b, _c| canon(a);
    t_add_p = |a, b, _c| add_p(a, b);
    t_sub_p = |a, b, _c| sub_p(a, b);
    t_reduce128 = |a, b, _c| reduce128(a, b);
    t_mul_p = |a, b, _c| mul_p(a, b, shr::<32>(b));
    t_reduce2 = |a, b, _c| reduce2(a, b);
    t_reduce3 = |a, b, c| reduce3(a, b, c);
    t_shifted = |a, _b, _c| shifted(a);
    t_across = |a, b, c| across([a, b, c, b, a, c, c, a]);
    t_transpose1 = |a, b, c| transpose([a, b, c, b, a, c, c, a])[1];
    t_transpose6 = |a, b, c| transpose([a, b, c, b, a, c, c, a])[6];
}
