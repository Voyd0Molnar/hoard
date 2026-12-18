HOARD @VERSION@ for Windows (64-bit), portable

Nothing is installed by this program itself. It needs two things this
folder cannot carry by itself: the Visual C++ runtime and Python 3.


1. Install the Visual C++ runtime (once per computer)

   Run vc_redist.x64.exe from this folder and follow its installer.
   It needs administrator rights.

   This build needs runtime version @RUNTIME_VERSION@ or newer, and
   vc_redist.x64.exe here is exactly that version. A Visual C++ runtime
   that other programs installed earlier may be older; run the installer
   anyway - it does nothing if a newer one is already there.

   Without it, hoard.exe does not start and Windows names a missing
   VCRUNTIME140.dll or MSVCP140.dll.


2. Install Python 3 and two of its packages (once per computer)

   HOARD learns your taste in Python. Install Python 3.10 or newer from
   https://www.python.org/downloads/ (the installer also adds the "py"
   launcher HOARD looks for), then, in a command prompt:

       py -3 -m pip install numpy pillow

   The CLIP add-on (likeness by look, search by description) is optional
   and large; for it, also:

       py -3 -m pip install torch regex

   Set HOARD_PYTHON to an interpreter's full path to use a different one.


3. Start the program

   Run hoard.exe. The folder can live anywhere, but keep its contents
   together: hoard.exe loads the files and subfolders next to it, the
   Python half (ml\) included.

   HOARD reads B.LAIR_QT's library, settings and sites where B.LAIR_QT
   keeps them. Its own settings and database are in your user profile,
   not in this folder.


4. Licenses

   HOARD is free software under the Mozilla Public License 2.0. The Qt
   libraries in this folder are used under the GNU LGPL 3.0. The texts
   are in the licenses folder; licenses\NOTICE.txt says what each one
   covers and where the source code of Qt is.


Source code and issues: https://github.com/Voyd0Molnar/hoard
