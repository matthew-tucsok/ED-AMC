; The installer, for Inno Setup 6. Called by build.py, which gives the version.
[Setup]
AppId={{6E0B8B0C-5C0E-4C8E-9A55-3B0D0D4B7A41}
AppName=ED-AMC
AppVersion={#Version}
AppVerName=ED-AMC {#Version}
AppPublisher=matthew-tucsok
AppPublisherURL=https://github.com/matthew-tucsok/ED-AMC
AppSupportURL=https://github.com/matthew-tucsok/ED-AMC
VersionInfoVersion={#Version}
; for this Windows user only: no administrator rights, and the program may keep its compiled parts beside itself
PrivilegesRequired=lowest
DefaultDirName={localappdata}\Programs\ED-AMC
DisableProgramGroupPage=yes
DisableDirPage=auto
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.19041
LicenseFile=..\LICENSE
InfoBeforeFile=before.txt
SetupIconFile=ED-AMC.ico
UninstallDisplayIcon={app}\ED-AMC.ico
OutputDir=..\build
OutputBaseFilename=ED-AMC-setup-{#Version}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes

[Tasks]
Name: desktopicon; Description: "{cm:CreateDesktopIcon}"; Flags: unchecked

[InstallDelete]
; parts of an older version that the new one no longer has
Type: filesandordirs; Name: "{app}\app"
Type: filesandordirs; Name: "{app}\edmapper"
Type: filesandordirs; Name: "{app}\docs"
Type: filesandordirs; Name: "{app}\python"

[Files]
Source: "..\build\ED-AMC\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{autoprograms}\ED-AMC"; Filename: "{app}\python\pythonw.exe"; Parameters: "-m app"; WorkingDir: "{app}"; IconFilename: "{app}\ED-AMC.ico"; Comment: "Elite Dangerous Advanced Mining Computer"
Name: "{autodesktop}\ED-AMC"; Filename: "{app}\python\pythonw.exe"; Parameters: "-m app"; WorkingDir: "{app}"; IconFilename: "{app}\ED-AMC.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\python\pythonw.exe"; Parameters: "-m app"; WorkingDir: "{app}"; Description: "{cm:LaunchProgram,ED-AMC}"; Flags: nowait postinstall skipifsilent
Filename: "{app}\python\pythonw.exe"; Parameters: "-m app"; WorkingDir: "{app}"; Flags: nowait; Check: IsUpdate

[UninstallDelete]
; what Python and numba compiled
Type: filesandordirs; Name: "{app}\app"
Type: filesandordirs; Name: "{app}\edmapper"
Type: filesandordirs; Name: "{app}\python"

[Code]
const
  SYNCHRONIZE = $100000;
  STILL_THERE = 258;

function OpenProcess(Access: DWORD; Inherit: BOOL; Id: DWORD): THandle; external 'OpenProcess@kernel32.dll stdcall';
function WaitForSingleObject(H: THandle; Milliseconds: DWORD): DWORD; external 'WaitForSingleObject@kernel32.dll stdcall';
function CloseHandle(H: THandle): BOOL; external 'CloseHandle@kernel32.dll stdcall';

{ ED-AMC itself started this installer (app/update.py) and is ending: /AFTER is its process number. }
function IsUpdate: Boolean;
begin
  Result := StrToIntDef(ExpandConstant('{param:AFTER|0}'), 0) > 0;
end;

function HasEnded: Boolean;
var
  H: THandle;
begin
  Result := True;
  H := OpenProcess(SYNCHRONIZE, False, StrToIntDef(ExpandConstant('{param:AFTER|0}'), 0));
  if H <> 0 then
  begin
    Result := WaitForSingleObject(H, 30000) <> STILL_THERE;
    CloseHandle(H);
  end;
end;

{ A running ED-AMC saves its flight and ends when it finds the file "quit" in its settings folder. }
procedure AskToQuit;
var
  Home: String;
  I: Integer;
begin
  Home := ExpandConstant('{localappdata}\ED-AMC');
  if DirExists(Home) and FileExists(ExpandConstant('{app}\python\pythonw.exe')) then
  begin
    SaveStringToFile(Home + '\quit', '', False);
    { it takes the file away when it is done; when none runs, nobody does }
    for I := 1 to 30 do
    begin
      if not FileExists(Home + '\quit') then Break;
      Sleep(500);
    end;
    DeleteFile(Home + '\quit');
  end;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  Result := '';
  if not IsUpdate then
    AskToQuit
  else if not HasEnded then
    Result := 'ED-AMC is still running. Quit it from its tray icon, then run the update again. Nothing was changed.';
end;

function InitializeUninstall: Boolean;
begin
  AskToQuit;
  Result := True;
end;
