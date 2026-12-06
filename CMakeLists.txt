cmake_minimum_required(VERSION 3.16)
project(astro_stacker
    VERSION 1.0.2
    DESCRIPTION "C++20/OpenMP deep-sky astrophotography stacking engine"
    HOMEPAGE_URL "https://github.com/jrmlhermitte/astro_stacker"
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ASTRO_NATIVE_ARCH "Optimize for the host CPU (-march=native); disable for portable/distro packages" ON)
option(ASTRO_INSTALL_DOCS "Install README and copyright into share/doc/astro-stacker (disable when debhelper handles docs)" ON)
option(ASTRO_CPACK_SHLIBDEPS "Use dpkg-shlibdeps for CPack DEB dependency detection" ON)

find_package(OpenMP REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(LIBRAW REQUIRED IMPORTED_TARGET libraw_r)

add_executable(astro_stacker
    cpp_stacker/src/frame_cache.cpp
    cpp_stacker/src/raw_loader.cpp
    cpp_stacker/src/calibration.cpp
    cpp_stacker/src/demosaic.cpp
    cpp_stacker/src/star_detector.cpp
    cpp_stacker/src/registration.cpp
    cpp_stacker/src/em_registration.cpp
    cpp_stacker/src/flat_field.cpp
    cpp_stacker/src/integrator.cpp
    cpp_stacker/src/io_export.cpp
    cpp_stacker/src/main.cpp
)

target_include_directories(astro_stacker PRIVATE cpp_stacker/include)

target_compile_options(astro_stacker PRIVATE
    -Wall -Wextra -pedantic
    $<$<AND:$<BOOL:${ASTRO_NATIVE_ARCH}>,$<CXX_COMPILER_ID:GNU,Clang>>:-march=native>
)

target_link_libraries(astro_stacker PRIVATE
    OpenMP::OpenMP_CXX
    PkgConfig::LIBRAW
)

include(GNUInstallDirs)
install(TARGETS astro_stacker RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES docs/astro_stacker.1 DESTINATION ${CMAKE_INSTALL_MANDIR}/man1)
install(CODE "
    execute_process(COMMAND \"${CMAKE_COMMAND}\" -E create_symlink
        astro_stacker
        \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_BINDIR}/astro-stacker\"
    )
    execute_process(COMMAND \"${CMAKE_COMMAND}\" -E create_symlink
        astro_stacker.1
        \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_MANDIR}/man1/astro-stacker.1\"
    )
")

if(ASTRO_INSTALL_DOCS)
    install(FILES README.md DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/doc/astro-stacker)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/debian/copyright")
        install(FILES debian/copyright DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/doc/astro-stacker)
    endif()
endif()

include(CTest)
if(BUILD_TESTING)
    add_test(NAME cli_version COMMAND astro_stacker --version)
    set_tests_properties(cli_version PROPERTIES
        PASS_REGULAR_EXPRESSION "astro_stacker ${PROJECT_VERSION}"
    )
    add_test(NAME cli_help COMMAND astro_stacker --help)
    set_tests_properties(cli_help PROPERTIES
        PASS_REGULAR_EXPRESSION "Usage:"
    )
endif()

# CPack configuration for quick standalone .deb builds (`cpack -G DEB`)
set(CPACK_PACKAGE_NAME "astro-stacker")
set(CPACK_PACKAGE_VENDOR "Julien Lhermitte")
set(CPACK_PACKAGE_CONTACT "Julien Lhermitte <705366+jrmlhermitte@users.noreply.github.com>")
set(CPACK_PACKAGE_HOMEPAGE_URL "${PROJECT_HOMEPAGE_URL}")
set(CPACK_PACKAGE_VERSION "${PROJECT_VERSION}")
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "${PROJECT_DESCRIPTION}")
set(CPACK_PACKAGE_DESCRIPTION
    "A pure-CPU C++20/OpenMP deep-sky astrophotography stacking engine for raw\nDSLR exposures. Performs LibRaw decoding with partial-row salvage,\nthermal-aware dark calibration, Malvar-He-Cutler linear demosaicing,\nchiral-triangle and star-free EM registration, optional blind synthetic\nflat-fielding, and Lanczos-3 Winsorized or EM temporal integration."
)
set(CPACK_GENERATOR "DEB")
set(CPACK_PACKAGING_INSTALL_PREFIX "/usr")
set(CPACK_DEBIAN_PACKAGE_NAME "astro-stacker")
set(CPACK_DEBIAN_FILE_NAME DEB-DEFAULT)
set(CPACK_DEBIAN_PACKAGE_SECTION "science")
set(CPACK_DEBIAN_PACKAGE_PRIORITY "optional")
set(CPACK_DEBIAN_PACKAGE_MAINTAINER "${CPACK_PACKAGE_CONTACT}")
set(CPACK_DEBIAN_PACKAGE_HOMEPAGE "${PROJECT_HOMEPAGE_URL}")
set(CPACK_DEBIAN_PACKAGE_SHLIBDEPS ${ASTRO_CPACK_SHLIBDEPS})
set(CPACK_STRIP_FILES ON)
include(CPack)
