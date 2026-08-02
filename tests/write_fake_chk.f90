program write_fake_chk
  implicit none
  integer, parameter :: dp = kind(1.0d0)
  integer, parameter :: num_bands = 3
  integer, parameter :: num_wann = 2
  integer, parameter :: num_kpts = 2
  integer, parameter :: nntot = 4
  integer, parameter :: num_exclude_bands = 0

  character(len=33) :: header
  integer :: exclude_bands(1)  ! size 0 in practice, but need an array; use unused
  real(dp) :: real_lattice(3,3), recip_lattice(3,3)
  integer :: mp_grid(3)
  real(dp) :: kpt_latt(3, num_kpts)
  character(len=20) :: chkpt1
  logical :: have_disentangled
  real(dp) :: omega_invariant
  logical :: lwindow(num_bands, num_kpts)
  integer :: ndimwin(num_kpts)
  complex(dp) :: u_matrix_opt(num_bands, num_wann, num_kpts)
  complex(dp) :: u_matrix(num_wann, num_wann, num_kpts)
  complex(dp) :: m_matrix(num_wann, num_wann, nntot, num_kpts)
  real(dp) :: wannier_centres(3, num_wann)
  real(dp) :: wannier_spreads(num_wann)

  integer :: chk_unit, i, j, k, l

  header = 'written on test at test'

  do j = 1, 3
    do i = 1, 3
      real_lattice(i,j) = 10.0d0*i + j
      recip_lattice(i,j) = 100.0d0*i + j
    end do
  end do

  mp_grid = (/2, 2, 1/)

  do k = 1, num_kpts
    do i = 1, 3
      kpt_latt(i,k) = 0.1d0*i + k
    end do
  end do

  have_disentangled = .true.
  omega_invariant = 3.14159d0

  ! Internally consistent lwindow/ndimwin: exactly ndimwin(k) True entries
  ! per k, matching real Wannier90's own convention (checked against a real
  ! LiF .chk). k=1: bands 1,2 in window. k=2: bands 2,3 in window.
  lwindow(:,:) = .false.
  lwindow(1,1) = .true.
  lwindow(2,1) = .true.
  lwindow(2,2) = .true.
  lwindow(3,2) = .true.
  ndimwin(1) = 2
  ndimwin(2) = 2

  ! Rows i > ndimwin(k) are zero, matching real Wannier90 output (padding,
  ! not meaningful data) -- verified against a real LiF .chk.
  u_matrix_opt(:,:,:) = cmplx(0.0d0, 0.0d0, kind=dp)
  do k = 1, num_kpts
    do j = 1, num_wann
      do i = 1, ndimwin(k)
        u_matrix_opt(i,j,k) = cmplx(1.0d0*i + 10.0d0*j, 0.5d0*k, kind=dp)
      end do
    end do
  end do

  do k = 1, num_kpts
    do j = 1, num_wann
      do i = 1, num_wann
        u_matrix(i,j,k) = cmplx(2.0d0*i + 20.0d0*j, 0.25d0*k, kind=dp)
      end do
    end do
  end do

  do l = 1, num_kpts
    do k = 1, nntot
      do j = 1, num_wann
        do i = 1, num_wann
          m_matrix(i,j,k,l) = cmplx(1.0d0*i, 1.0d0*j + 0.1d0*k + 0.01d0*l, kind=dp)
        end do
      end do
    end do
  end do

  do j = 1, num_wann
    do i = 1, 3
      wannier_centres(i,j) = 7.0d0*i + j
    end do
  end do

  do i = 1, num_wann
    wannier_spreads(i) = 1.5d0*i
  end do

  chk_unit = 10
  open(unit=chk_unit, file='fake.chk', form='unformatted')

  write(chk_unit) header
  write(chk_unit) num_bands
  write(chk_unit) num_exclude_bands
  write(chk_unit) (exclude_bands(i), i=1, num_exclude_bands)
  write(chk_unit) ((real_lattice(i,j), i=1,3), j=1,3)
  write(chk_unit) ((recip_lattice(i,j), i=1,3), j=1,3)
  write(chk_unit) num_kpts
  write(chk_unit) (mp_grid(i), i=1,3)
  write(chk_unit) ((kpt_latt(i,k), i=1,3), k=1,num_kpts)
  write(chk_unit) nntot
  write(chk_unit) num_wann
  chkpt1 = adjustl(trim('1to2'))
  write(chk_unit) chkpt1
  write(chk_unit) have_disentangled
  write(chk_unit) omega_invariant
  write(chk_unit) ((lwindow(i,k), i=1,num_bands), k=1,num_kpts)
  write(chk_unit) (ndimwin(k), k=1,num_kpts)
  write(chk_unit) (((u_matrix_opt(i,j,k), i=1,num_bands), j=1,num_wann), k=1,num_kpts)
  write(chk_unit) (((u_matrix(i,j,k), i=1,num_wann), j=1,num_wann), k=1,num_kpts)
  write(chk_unit) ((((m_matrix(i,j,k,l), i=1,num_wann), j=1,num_wann), k=1,nntot), l=1,num_kpts)
  write(chk_unit) ((wannier_centres(i,j), i=1,3), j=1,num_wann)
  write(chk_unit) (wannier_spreads(i), i=1,num_wann)

  close(chk_unit)

end program write_fake_chk
