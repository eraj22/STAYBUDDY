import '../models/owner_section_edit.dart';
import '../utils/validators.dart';
import '../models/owner_registration_draft.dart';
import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../theme.dart';
import '../widgets/responsive_shell.dart';
import '../widgets/video_background.dart';

import 'owner_step_images.dart';
import '../widgets/step_next_arrow.dart';
import '../widgets/web_centered.dart';

// =============================================================================
// COLORS
// =============================================================================

const Color _darkTeal1 = Color(0xFF063F42);
const Color _darkTeal2 = Color(0xFF023336);
const Color _darkTeal3 = Color(0xFF021F22);

const Color _fieldText = Color(0xFF183636);
const Color _fieldHint = Color(0xFF81908F);
const Color _fieldIcon = Color(0xFF07595C);

const Color _danger = Color(0xFFE25A5A);
const Color _warning = Color(0xFFF2A33A);
const Color _success = Color(0xFF54C49A);

// =============================================================================
// SHARED STEP SHELL
// =============================================================================

class _StepShell extends StatelessWidget {
  final int step;
  final String title;
  final String subtitle;

  final AnimationController anim;
  final Animation<double> fade;
  final Animation<double> slide;

  final Widget child;
  final Widget? bottomBar;
  final bool editing;

  const _StepShell({
    required this.step,
    required this.title,
    required this.subtitle,
    required this.anim,
    required this.fade,
    required this.slide,
    required this.child,
    this.bottomBar,
    this.editing = false,
  });

  @override
  Widget build(BuildContext context) {
    final keyboardHeight = MediaQuery.viewInsetsOf(context).bottom;

    return ResponsiveShell(
      child: Scaffold(
        resizeToAvoidBottomInset: true,
        backgroundColor: Colors.transparent,
        bottomNavigationBar: bottomBar,
        body: VideoBackground(
          webMaxWidth: WebCentered.page,
          assetPath: 'assets/images/background.mp4',
          overlayOpacity: 0.28,
          cardMargin: const EdgeInsets.all(14),
          cardRadius: 32,
          child: SafeArea(
            child: SingleChildScrollView(
              physics: const BouncingScrollPhysics(),
              keyboardDismissBehavior: ScrollViewKeyboardDismissBehavior.onDrag,
              padding: EdgeInsets.fromLTRB(18, 12, 18, 24 + keyboardHeight),
              child: AnimatedBuilder(
                animation: anim,
                builder: (context, animatedChild) {
                  return Transform.translate(
                    offset: Offset(0, slide.value),
                    child: Opacity(opacity: fade.value, child: animatedChild),
                  );
                },
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    _StepHeader(
                      step: step,
                      title: title,
                      subtitle: subtitle,
                      editing: editing,
                    ),

                    const SizedBox(height: 18),

                    child,
                  ],
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }
}

// =============================================================================
// STEP HEADER
// =============================================================================

class _StepHeader extends StatelessWidget {
  final int step;
  final String title;
  final String subtitle;
  final bool editing;

  const _StepHeader({
    required this.step,
    required this.title,
    required this.subtitle,
    this.editing = false,
  });

  @override
  Widget build(BuildContext context) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Row(
          children: [
            InkWell(
              onTap: () => Navigator.maybePop(context),
              borderRadius: BorderRadius.circular(50),
              child: Container(
                width: 42,
                height: 42,
                decoration: BoxDecoration(
                  color: const Color(0xFF02383B).withOpacity(0.56),
                  shape: BoxShape.circle,
                  border: Border.all(color: Colors.white.withOpacity(0.22)),
                ),
                child: const Icon(
                  Icons.arrow_back_rounded,
                  color: Colors.white,
                  size: 20,
                ),
              ),
            ),

            const Spacer(),

            if (!editing)
              Container(
                padding: const EdgeInsets.symmetric(
                  horizontal: 11,
                  vertical: 6,
                ),
                decoration: BoxDecoration(
                  color: const Color(0xFF02383B).withOpacity(0.60),
                  borderRadius: BorderRadius.circular(17),
                  border: Border.all(
                    color: AppTheme.tealMint.withOpacity(0.24),
                  ),
                ),
                child: Text(
                  'Step $step of 9',
                  style: GoogleFonts.dmSans(
                    color: Colors.white,
                    fontSize: 10,
                    fontWeight: FontWeight.w700,
                  ),
                ),
              ),
            if (!editing) ...[
              const SizedBox(width: 8),
              const StepNextArrow(),
            ],
          ],
        ),

        if (!editing) ...[
          const SizedBox(height: 16),
          _ProgressBar(step: step),
          const SizedBox(height: 16),
        ] else
          const SizedBox(height: 16),

        Text(
          title,
          style: GoogleFonts.dmSans(
            color: Colors.white,
            fontSize: 36,
            height: 1.03,
            fontWeight: FontWeight.w700,
          ),
        ),

        const SizedBox(height: 10),

        Text(
          subtitle,
          style: GoogleFonts.dmSans(
            color: Colors.white.withOpacity(0.70),
            fontSize: 13,
            height: 1.4,
            fontWeight: FontWeight.w500,
          ),
        ),
      ],
    );
  }
}

// =============================================================================
// PROGRESS BAR
// =============================================================================

class _ProgressBar extends StatelessWidget {
  final int step;

  const _ProgressBar({required this.step});

  @override
  Widget build(BuildContext context) {
    return Row(
      children: List.generate(9, (index) {
        final active = index < step;

        return Expanded(
          child: Container(
            height: active ? 4 : 3,
            margin: EdgeInsets.only(right: index < 8 ? 5 : 0),
            decoration: BoxDecoration(
              color: active
                  ? AppTheme.tealMint
                  : Colors.white.withOpacity(0.22),
              borderRadius: BorderRadius.circular(3),
            ),
          ),
        );
      }),
    );
  }
}

// =============================================================================
// MAIN DARK GLASS CARD
// =============================================================================

class _GlassStepCard extends StatelessWidget {
  final IconData icon;
  final String title;
  final String subtitle;
  final List<Widget> children;

  const _GlassStepCard({
    required this.icon,
    required this.title,
    required this.subtitle,
    required this.children,
  });

  @override
  Widget build(BuildContext context) {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.fromLTRB(18, 16, 18, 20),
      decoration: BoxDecoration(
        gradient: LinearGradient(
          begin: Alignment.topLeft,
          end: Alignment.bottomRight,
          colors: [
            _darkTeal1.withOpacity(0.90),
            _darkTeal2.withOpacity(0.90),
            _darkTeal3.withOpacity(0.93),
          ],
        ),
        borderRadius: BorderRadius.circular(28),
        border: Border.all(
          color: AppTheme.tealMint.withOpacity(0.22),
          width: 0.9,
        ),
        boxShadow: [
          BoxShadow(
            color: Colors.black.withOpacity(0.28),
            blurRadius: 26,
            offset: const Offset(0, 11),
          ),
        ],
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Center(
            child: Container(
              width: 38,
              height: 4,
              margin: const EdgeInsets.only(bottom: 16),
              decoration: BoxDecoration(
                color: AppTheme.tealMint.withOpacity(0.30),
                borderRadius: BorderRadius.circular(3),
              ),
            ),
          ),

          Row(
            children: [
              Container(
                width: 44,
                height: 44,
                decoration: BoxDecoration(
                  color: AppTheme.teal.withOpacity(0.22),
                  borderRadius: BorderRadius.circular(13),
                  border: Border.all(
                    color: AppTheme.tealMint.withOpacity(0.18),
                  ),
                ),
                child: Icon(icon, color: AppTheme.tealMint, size: 21),
              ),

              const SizedBox(width: 11),

              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      title,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: GoogleFonts.dmSans(
                        color: Colors.white,
                        fontSize: 20,
                        fontWeight: FontWeight.w700,
                      ),
                    ),

                    const SizedBox(height: 3),

                    Text(
                      subtitle,
                      maxLines: 2,
                      overflow: TextOverflow.ellipsis,
                      style: GoogleFonts.dmSans(
                        color: Colors.white.withOpacity(0.50),
                        fontSize: 9,
                        height: 1.35,
                      ),
                    ),
                  ],
                ),
              ),
            ],
          ),

          const SizedBox(height: 18),

          ...children,
        ],
      ),
    );
  }
}

// =============================================================================
// SHARED SECTION LABEL
// =============================================================================

Widget _label(String text, {IconData? icon}) {
  return Padding(
    padding: const EdgeInsets.only(bottom: 9),
    child: Row(
      children: [
        if (icon != null) ...[
          Container(
            width: 27,
            height: 27,
            decoration: BoxDecoration(
              color: AppTheme.teal.withOpacity(0.16),
              borderRadius: BorderRadius.circular(8),
            ),
            child: Icon(icon, size: 14, color: AppTheme.tealMint),
          ),
          const SizedBox(width: 8),
        ],

        Expanded(
          child: Text(
            text,
            style: GoogleFonts.dmSans(
              color: Colors.white,
              fontSize: 11,
              fontWeight: FontWeight.w800,
            ),
          ),
        ),
      ],
    ),
  );
}

// =============================================================================
// YES / NO CONTROL
// =============================================================================

Widget _yesNo(String label, bool value, ValueChanged<bool> onChange) {
  return Padding(
    padding: const EdgeInsets.only(bottom: 11),
    child: LayoutBuilder(
      builder: (context, constraints) {
        if (constraints.maxWidth < 280) {
          return Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                label,
                style: GoogleFonts.dmSans(
                  color: Colors.white.withOpacity(0.82),
                  fontSize: 11,
                  fontWeight: FontWeight.w600,
                ),
              ),

              const SizedBox(height: 8),

              Row(
                children: [
                  Expanded(
                    child: _choiceButton(
                      text: 'Yes',
                      selected: value,
                      onTap: () => onChange(true),
                    ),
                  ),
                  const SizedBox(width: 8),
                  Expanded(
                    child: _choiceButton(
                      text: 'No',
                      selected: !value,
                      onTap: () => onChange(false),
                    ),
                  ),
                ],
              ),
            ],
          );
        }

        return Row(
          children: [
            Expanded(
              child: Text(
                label,
                style: GoogleFonts.dmSans(
                  color: Colors.white.withOpacity(0.82),
                  fontSize: 11,
                  fontWeight: FontWeight.w600,
                ),
              ),
            ),

            const SizedBox(width: 10),

            _choiceButton(
              text: 'Yes',
              selected: value,
              onTap: () => onChange(true),
            ),

            const SizedBox(width: 7),

            _choiceButton(
              text: 'No',
              selected: !value,
              onTap: () => onChange(false),
            ),
          ],
        );
      },
    ),
  );
}

Widget _choiceButton({
  required String text,
  required bool selected,
  required VoidCallback onTap,
}) {
  return InkWell(
    onTap: onTap,
    borderRadius: BorderRadius.circular(10),
    child: AnimatedContainer(
      duration: const Duration(milliseconds: 160),
      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 8),
      decoration: BoxDecoration(
        color: selected
            ? AppTheme.teal
            : const Color(0xFF011F21).withOpacity(0.58),
        borderRadius: BorderRadius.circular(10),
        border: Border.all(
          color: selected
              ? AppTheme.tealMint.withOpacity(0.42)
              : Colors.white.withOpacity(0.12),
        ),
      ),
      child: Text(
        text,
        textAlign: TextAlign.center,
        style: GoogleFonts.dmSans(
          color: selected ? Colors.white : Colors.white.withOpacity(0.58),
          fontSize: 10,
          fontWeight: FontWeight.w700,
        ),
      ),
    ),
  );
}

// =============================================================================
// CHECK OPTION
// =============================================================================

Widget _check(
  String label,
  bool value,
  ValueChanged<bool> onChange, {
  IconData? icon,
}) {
  return InkWell(
    onTap: () => onChange(!value),
    borderRadius: BorderRadius.circular(12),
    child: Container(
      width: double.infinity,
      margin: const EdgeInsets.only(bottom: 7),
      padding: const EdgeInsets.symmetric(horizontal: 11, vertical: 10),
      decoration: BoxDecoration(
        color: value
            ? AppTheme.teal.withOpacity(0.16)
            : const Color(0xFF011F21).withOpacity(0.48),
        borderRadius: BorderRadius.circular(12),
        border: Border.all(
          color: value
              ? AppTheme.tealMint.withOpacity(0.44)
              : Colors.white.withOpacity(0.10),
        ),
      ),
      child: Row(
        children: [
          AnimatedContainer(
            duration: const Duration(milliseconds: 160),
            width: 21,
            height: 21,
            decoration: BoxDecoration(
              color: value ? AppTheme.teal : Colors.transparent,
              borderRadius: BorderRadius.circular(6),
              border: Border.all(
                color: value
                    ? AppTheme.tealMint
                    : Colors.white.withOpacity(0.24),
              ),
            ),
            child: value
                ? const Icon(Icons.check_rounded, color: Colors.white, size: 13)
                : null,
          ),

          const SizedBox(width: 9),

          if (icon != null) ...[
            Icon(icon, size: 15, color: AppTheme.tealMint),
            const SizedBox(width: 7),
          ],

          Expanded(
            child: Text(
              label,
              style: GoogleFonts.dmSans(
                color: Colors.white.withOpacity(value ? 0.90 : 0.68),
                fontSize: 10,
                fontWeight: value ? FontWeight.w700 : FontWeight.w500,
              ),
            ),
          ),
        ],
      ),
    ),
  );
}

// =============================================================================
// WHITE INPUT FIELD
// =============================================================================

Widget _field(
  TextEditingController ctrl,
  String hint,
  IconData icon, {
  int maxLines = 1,
  TextInputType? type,
  TextInputAction? action,
  ValueChanged<String>? onSubmitted,
}) {
  return Container(
    width: double.infinity,
    decoration: BoxDecoration(
      color: Colors.white.withOpacity(0.94),
      borderRadius: BorderRadius.circular(14),
      border: Border.all(color: Colors.white.withOpacity(0.30)),
    ),
    child: TextField(
      controller: ctrl,
      maxLines: maxLines,
      keyboardType: type,
      inputFormatters: type == TextInputType.number ? Validators.digitsOnly : null,
      textInputAction: action,
      onSubmitted: onSubmitted,
      style: GoogleFonts.dmSans(
        color: _fieldText,
        fontSize: 13,
        fontWeight: FontWeight.w500,
      ),
      decoration: InputDecoration(
        hintText: hint,
        hintStyle: GoogleFonts.dmSans(color: _fieldHint, fontSize: 11),
        prefixIcon: Icon(icon, size: 18, color: _fieldIcon),
        border: InputBorder.none,
        contentPadding: const EdgeInsets.symmetric(
          horizontal: 14,
          vertical: 14,
        ),
      ),
    ),
  );
}

// =============================================================================
// DIVIDER
// =============================================================================

Widget _divider() {
  return Padding(
    padding: const EdgeInsets.symmetric(vertical: 7),
    child: Divider(
      height: 1,
      thickness: 0.7,
      color: Colors.white.withOpacity(0.10),
    ),
  );
}

// =============================================================================
// INFO BOX
// =============================================================================

Widget _infoBox(String text) {
  return Container(
    width: double.infinity,
    padding: const EdgeInsets.all(12),
    decoration: BoxDecoration(
      color: AppTheme.teal.withOpacity(0.12),
      borderRadius: BorderRadius.circular(13),
      border: Border.all(color: AppTheme.tealMint.withOpacity(0.20)),
    ),
    child: Row(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        const Icon(
          Icons.info_outline_rounded,
          color: AppTheme.tealMint,
          size: 17,
        ),

        const SizedBox(width: 9),

        Expanded(
          child: Text(
            text,
            style: GoogleFonts.dmSans(
              color: Colors.white.withOpacity(0.68),
              fontSize: 10,
              height: 1.45,
            ),
          ),
        ),
      ],
    ),
  );
}

// =============================================================================
// NEXT BUTTON
// =============================================================================

Widget _nextBtn(
  BuildContext context,
  String label,
  IconData icon,
  Widget next, {
  bool Function()? canContinue,
}) {
  void go() {
    if (canContinue != null && !canContinue()) return;
    FocusScope.of(context).unfocus();

    Navigator.push(context, MaterialPageRoute(builder: (_) => next));
  }

  // The header's → arrow runs exactly the same action.
  StepNav.register(context, go);
  return SizedBox(
    width: double.infinity,
    height: 50,
    child: ElevatedButton(
      onPressed: go,
      style: ElevatedButton.styleFrom(
        backgroundColor: AppTheme.teal,
        foregroundColor: Colors.white,
        elevation: 0,
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(15)),
      ),
      child: Row(
        mainAxisAlignment: MainAxisAlignment.center,
        children: [
          Flexible(
            child: Text(
              label,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: GoogleFonts.dmSans(
                fontSize: 13,
                fontWeight: FontWeight.w800,
              ),
            ),
          ),

          const SizedBox(width: 9),

          Container(
            width: 25,
            height: 25,
            decoration: BoxDecoration(
              color: Colors.white.withOpacity(0.16),
              shape: BoxShape.circle,
            ),
            child: Icon(icon, size: 14),
          ),
        ],
      ),
    ),
  );
}

// =============================================================================
// ADD BUTTON
// =============================================================================

Widget _addButton(VoidCallback onTap) {
  return InkWell(
    onTap: onTap,
    borderRadius: BorderRadius.circular(14),
    child: Container(
      width: 48,
      height: 48,
      decoration: BoxDecoration(
        color: AppTheme.teal,
        borderRadius: BorderRadius.circular(14),
        boxShadow: [
          BoxShadow(
            color: AppTheme.teal.withOpacity(0.20),
            blurRadius: 12,
            offset: const Offset(0, 5),
          ),
        ],
      ),
      child: const Icon(Icons.add_rounded, color: Colors.white, size: 21),
    ),
  );
}

// =============================================================================
// ADDED ITEM
// =============================================================================

Widget _addedItem({
  required String text,
  required VoidCallback onDelete,
  IconData icon = Icons.check_circle_outline_rounded,
}) {
  return Container(
    width: double.infinity,
    margin: const EdgeInsets.only(bottom: 7),
    padding: const EdgeInsets.symmetric(horizontal: 11, vertical: 9),
    decoration: BoxDecoration(
      color: AppTheme.teal.withOpacity(0.13),
      borderRadius: BorderRadius.circular(11),
      border: Border.all(color: AppTheme.tealMint.withOpacity(0.20)),
    ),
    child: Row(
      children: [
        Icon(icon, color: AppTheme.tealMint, size: 15),

        const SizedBox(width: 8),

        Expanded(
          child: Text(
            text,
            style: GoogleFonts.dmSans(
              color: Colors.white.withOpacity(0.82),
              fontSize: 10,
              fontWeight: FontWeight.w600,
            ),
          ),
        ),

        InkWell(
          onTap: onDelete,
          borderRadius: BorderRadius.circular(20),
          child: const Padding(
            padding: EdgeInsets.all(3),
            child: Icon(
              Icons.close_rounded,
              color: AppTheme.tealMint,
              size: 15,
            ),
          ),
        ),
      ],
    ),
  );
}

// =============================================================================
// STEP 6 — MESS & FOOD
// =============================================================================

class OwnerStepMess extends StatefulWidget {
  final OwnerSectionEdit? edit;
  final String ownerEmail;
  final String ownerName;
  final String hostelName;
  final String hostelType;
  final String city;
  final String address;
  final String area;

  final double latitude;
  final double longitude;
  final int totalFloors;
  final int totalRooms;
  final int totalCapacity;
  final List<Map<String, dynamic>> roomTypes;
  final List<String> facilities;

  const OwnerStepMess({
    super.key,
    this.edit,
    required this.ownerEmail,
    required this.ownerName,
    required this.hostelName,
    required this.hostelType,
    required this.city,
    required this.address,
    this.area = '',
    required this.latitude,
    required this.longitude,
    required this.totalFloors,
    required this.totalRooms,
    required this.totalCapacity,
    required this.roomTypes,
    required this.facilities,
  });

  @override
  State<OwnerStepMess> createState() => _OwnerStepMessState();
}

class _OwnerStepMessState extends State<OwnerStepMess>
    with
        SingleTickerProviderStateMixin,
        OwnerDraftState<OwnerStepMess>,
        OwnerSectionEditState<OwnerStepMess> {
  void _restoreEditSection(Map<String, dynamic> data) {
    final p = Map<String, dynamic>.from(data['mess_info'] as Map? ?? {});
    _messIncluded = p['mess_included'] == true;
    _extraCharges = p['extra_mess_charges'] == true;
    _chargesCtrl.text = p['mess_charges']?.toString() ?? '';
    _mealsPerDay = int.tryParse(p['meals_per_day']?.toString() ?? '') ?? 3;
    _mealType = p['meal_type']?.toString() ?? 'Both';
    _menu
      ..clear()
      ..addAll(List<String>.from(p['menu_items'] as List? ?? []));
    _timings
      ..clear()
      ..addAll(List<String>.from(p['meal_timings'] as List? ?? []));
  }

  Future<void> _saveChanges() async {
    await saveSection({
      'mess_info': {
        'mess_included': _messIncluded,
        'extra_mess_charges': _extraCharges,
        'mess_charges': _chargesCtrl.text.trim(),
        'meals_per_day': _mealsPerDay,
        'meal_type': _mealType,
        'menu_items': List<String>.from(_menu),
        'meal_timings': List<String>.from(_timings),
      },
    });
  }

  @override
  OwnerSectionEdit? get sectionEdit => widget.edit;

  @override
  String get draftEmail => widget.ownerEmail;
  @override
  String get draftStep => 'OwnerStepMess';
  @override
  Map<String, dynamic> draftArguments() => {
    'ownerEmail': widget.ownerEmail,
    'ownerName': widget.ownerName,
    'hostelName': widget.hostelName,
    'hostelType': widget.hostelType,
    'city': widget.city,
    'address': widget.address,
    'area': widget.area,
    'latitude': widget.latitude,
    'longitude': widget.longitude,
    'totalFloors': widget.totalFloors,
    'totalRooms': widget.totalRooms,
    'totalCapacity': widget.totalCapacity,
    'roomTypes': widget.roomTypes,
    'facilities': widget.facilities,
  };
  @override
  Map<String, dynamic> draftFields() => {
    '_chargesCtrl': _chargesCtrl.text,
    '_menuCtrl': _menuCtrl.text,
    '_timingCtrl': _timingCtrl.text,
    '_messIncluded': _messIncluded,
    '_extraCharges': _extraCharges,
    '_mealsPerDay': _mealsPerDay,
    '_mealType': _mealType,
    '_menu': _menu,
    '_timings': _timings,
  };
  @override
  void restoreDraftFields(Map<String, dynamic> d) {
    if (d.containsKey('_chargesCtrl')) {
      _chargesCtrl.text = d['_chargesCtrl'] as String;
    }
    if (d.containsKey('_menuCtrl')) {
      _menuCtrl.text = d['_menuCtrl'] as String;
    }
    if (d.containsKey('_timingCtrl')) {
      _timingCtrl.text = d['_timingCtrl'] as String;
    }
    if (d.containsKey('_messIncluded')) {
      _messIncluded = d['_messIncluded'] as bool;
    }
    if (d.containsKey('_extraCharges')) {
      _extraCharges = d['_extraCharges'] as bool;
    }
    if (d.containsKey('_mealsPerDay')) {
      _mealsPerDay = d['_mealsPerDay'] as int;
    }
    if (d.containsKey('_mealType')) {
      _mealType = d['_mealType'] as String;
    }
    if (d.containsKey('_menu')) {
      _menu
        ..clear()
        ..addAll(List<String>.from(d['_menu']));
    }
    if (d.containsKey('_timings')) {
      _timings
        ..clear()
        ..addAll(List<String>.from(d['_timings']));
    }
  }

  bool _messIncluded = true;
  bool _extraCharges = false;

  int _mealsPerDay = 3;

  String _mealType = 'Both';

  final _chargesCtrl = TextEditingController();

  final _menuCtrl = TextEditingController();

  final _timingCtrl = TextEditingController();

  final List<String> _menu = [];

  final List<String> _timings = [];

  late final AnimationController _anim;
  late final Animation<double> _fade;
  late final Animation<double> _slide;

  @override
  void initState() {
    super.initState();

    _anim = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 750),
    );

    _fade = CurvedAnimation(parent: _anim, curve: Curves.easeOut);

    _slide = Tween<double>(
      begin: 30,
      end: 0,
    ).animate(CurvedAnimation(parent: _anim, curve: Curves.easeOutCubic));

    _anim.forward();
    if (widget.edit != null) _restoreEditSection(widget.edit!.initialData);
  }

  @override
  void dispose() {
    _anim.dispose();

    _chargesCtrl.dispose();
    _menuCtrl.dispose();
    _timingCtrl.dispose();

    super.dispose();
  }

  void _addTiming() {
    final value = _timingCtrl.text.trim();

    if (value.isEmpty) return;

    if (_timings.any((item) => item.toLowerCase() == value.toLowerCase())) {
      return;
    }

    setState(() {
      _timings.add(value);
      _timingCtrl.clear();
    });

    FocusScope.of(context).unfocus();
  }

  void _addMenuItem() {
    final value = _menuCtrl.text.trim();

    if (value.isEmpty) return;

    if (_menu.any((item) => item.toLowerCase() == value.toLowerCase())) {
      return;
    }

    setState(() {
      _menu.add(value);
      _menuCtrl.clear();
    });

    FocusScope.of(context).unfocus();
  }

  @override
  Widget build(BuildContext context) {
    return _StepShell(
      editing: widget.edit != null,
      bottomBar: widget.edit == null
          ? null
          : OwnerSaveChangesBar(onSave: _saveChanges, saving: savingSection),
      step: 6,
      title: 'Mess & Food\nDetails',
      subtitle: 'Set up food arrangements for your residents.',
      anim: _anim,
      fade: _fade,
      slide: _slide,
      child: _GlassStepCard(
        icon: Icons.restaurant_rounded,
        title: 'Food Arrangement',
        subtitle: 'Configure mess, meals and timings',
        children: [
          _yesNo('Is mess included in rent?', _messIncluded, (value) {
            setState(() {
              _messIncluded = value;

              if (value) {
                _extraCharges = false;
              }
            });
          }),

          if (!_messIncluded) ...[
            _yesNo('Additional mess charges available?', _extraCharges, (
              value,
            ) {
              setState(() {
                _extraCharges = value;
              });
            }),

            if (_extraCharges) ...[
              _field(
                _chargesCtrl,
                'Monthly mess charges (PKR)',
                Icons.payments_outlined,
                type: TextInputType.number,
              ),

              const SizedBox(height: 13),
            ],
          ],

          _divider(),

          const SizedBox(height: 9),

          _label('Meals per day', icon: Icons.restaurant_rounded),

          Container(
            width: double.infinity,
            padding: const EdgeInsets.symmetric(vertical: 13),
            decoration: BoxDecoration(
              color: const Color(0xFF011F21).withOpacity(0.48),
              borderRadius: BorderRadius.circular(14),
              border: Border.all(color: Colors.white.withOpacity(0.10)),
            ),
            child: Row(
              mainAxisAlignment: MainAxisAlignment.center,
              children: [
                _counterButton(Icons.remove_rounded, () {
                  if (_mealsPerDay > 1) {
                    setState(() {
                      _mealsPerDay--;
                    });
                  }
                }),

                const SizedBox(width: 28),

                Column(
                  children: [
                    Text(
                      '$_mealsPerDay',
                      style: GoogleFonts.dmSans(
                        color: AppTheme.tealMint,
                        fontSize: 24,
                        fontWeight: FontWeight.w800,
                      ),
                    ),

                    Text(
                      _mealsPerDay == 1 ? 'meal' : 'meals',
                      style: GoogleFonts.dmSans(
                        color: Colors.white.withOpacity(0.42),
                        fontSize: 8,
                      ),
                    ),
                  ],
                ),

                const SizedBox(width: 28),

                _counterButton(Icons.add_rounded, () {
                  if (_mealsPerDay < 5) {
                    setState(() {
                      _mealsPerDay++;
                    });
                  }
                }),
              ],
            ),
          ),

          const SizedBox(height: 16),

          _label('Meal Type', icon: Icons.set_meal_rounded),

          Wrap(
            spacing: 8,
            runSpacing: 8,
            children: ['Veg Only', 'Non-Veg Only', 'Both'].map((type) {
              final selected = _mealType == type;

              return InkWell(
                onTap: () {
                  setState(() {
                    _mealType = type;
                  });
                },
                borderRadius: BorderRadius.circular(12),
                child: AnimatedContainer(
                  duration: const Duration(milliseconds: 160),
                  padding: const EdgeInsets.symmetric(
                    horizontal: 13,
                    vertical: 9,
                  ),
                  decoration: BoxDecoration(
                    color: selected
                        ? AppTheme.teal
                        : const Color(0xFF011F21).withOpacity(0.48),
                    borderRadius: BorderRadius.circular(12),
                    border: Border.all(
                      color: selected
                          ? AppTheme.tealMint.withOpacity(0.45)
                          : Colors.white.withOpacity(0.10),
                    ),
                  ),
                  child: Text(
                    type,
                    style: GoogleFonts.dmSans(
                      color: selected
                          ? Colors.white
                          : Colors.white.withOpacity(0.62),
                      fontSize: 10,
                      fontWeight: FontWeight.w700,
                    ),
                  ),
                ),
              );
            }).toList(),
          ),

          const SizedBox(height: 17),

          _label('Meal Timings', icon: Icons.schedule_rounded),

          if (_timings.isNotEmpty) ...[
            ..._timings.map(
              (timing) => _addedItem(
                text: timing,
                icon: Icons.schedule_rounded,
                onDelete: () {
                  setState(() {
                    _timings.remove(timing);
                  });
                },
              ),
            ),

            const SizedBox(height: 3),
          ],

          _responsiveAddRow(
            context: context,
            field: _field(
              _timingCtrl,
              'e.g. Breakfast: 8 AM',
              Icons.access_time_rounded,
              action: TextInputAction.done,
              onSubmitted: (_) => _addTiming(),
            ),
            onAdd: _addTiming,
          ),

          const SizedBox(height: 17),

          _label('Menu Items', icon: Icons.menu_book_rounded),

          Text(
            'Optional — add example meals offered by your mess.',
            style: GoogleFonts.dmSans(
              color: Colors.white.withOpacity(0.42),
              fontSize: 9,
            ),
          ),

          const SizedBox(height: 9),

          if (_menu.isNotEmpty) ...[
            Wrap(
              spacing: 7,
              runSpacing: 7,
              children: _menu.map((item) {
                return Container(
                  padding: const EdgeInsets.fromLTRB(10, 7, 5, 7),
                  decoration: BoxDecoration(
                    color: _success.withOpacity(0.14),
                    borderRadius: BorderRadius.circular(11),
                    border: Border.all(color: _success.withOpacity(0.35)),
                  ),
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Icon(
                        Icons.restaurant_menu_rounded,
                        color: _success,
                        size: 13,
                      ),

                      const SizedBox(width: 6),

                      Text(
                        item,
                        style: GoogleFonts.dmSans(
                          color: Colors.white,
                          fontSize: 10,
                          fontWeight: FontWeight.w600,
                        ),
                      ),

                      const SizedBox(width: 5),

                      InkWell(
                        onTap: () {
                          setState(() {
                            _menu.remove(item);
                          });
                        },
                        child: const Icon(
                          Icons.close_rounded,
                          color: _success,
                          size: 14,
                        ),
                      ),
                    ],
                  ),
                );
              }).toList(),
            ),

            const SizedBox(height: 9),
          ],

          _responsiveAddRow(
            context: context,
            field: _field(
              _menuCtrl,
              'e.g. Biryani',
              Icons.restaurant_menu_rounded,
              action: TextInputAction.done,
              onSubmitted: (_) => _addMenuItem(),
            ),
            onAdd: _addMenuItem,
          ),

          const SizedBox(height: 20),

          if (widget.edit == null)
            _nextBtn(
              context,
              'Next: Safety & Security',
              Icons.security_rounded,
              OwnerStepSafety(
                ownerEmail: widget.ownerEmail,
                ownerName: widget.ownerName,
                hostelName: widget.hostelName,
                hostelType: widget.hostelType,
                city: widget.city,
                address: widget.address,
                area: widget.area,
                latitude: widget.latitude,
                longitude: widget.longitude,
                totalFloors: widget.totalFloors,
                totalRooms: widget.totalRooms,
                totalCapacity: widget.totalCapacity,
                roomTypes: widget.roomTypes,
                facilities: widget.facilities,
                messIncluded: _messIncluded,
                extraMessCharges: _extraCharges,
                messCharges: _extraCharges ? _chargesCtrl.text.trim() : '',
                mealsPerDay: _mealsPerDay,
                mealType: _mealType,
                mealTimings: List<String>.from(_timings),
                menuItems: List<String>.from(_menu),
              ),
            ),
        ],
      ),
    );
  }

  Widget _counterButton(IconData icon, VoidCallback onTap) {
    return InkWell(
      onTap: onTap,
      borderRadius: BorderRadius.circular(50),
      child: Container(
        width: 42,
        height: 42,
        decoration: BoxDecoration(
          color: AppTheme.teal.withOpacity(0.20),
          shape: BoxShape.circle,
          border: Border.all(color: AppTheme.tealMint.withOpacity(0.24)),
        ),
        child: Icon(icon, size: 18, color: AppTheme.tealMint),
      ),
    );
  }
}

// =============================================================================
// RESPONSIVE ADD ROW
// =============================================================================

Widget _responsiveAddRow({
  required BuildContext context,
  required Widget field,
  required VoidCallback onAdd,
}) {
  return LayoutBuilder(
    builder: (context, constraints) {
      if (constraints.maxWidth < 250) {
        return Column(
          children: [
            field,

            const SizedBox(height: 8),

            SizedBox(
              width: double.infinity,
              height: 46,
              child: ElevatedButton.icon(
                onPressed: onAdd,
                style: ElevatedButton.styleFrom(
                  backgroundColor: AppTheme.teal,
                  foregroundColor: Colors.white,
                  elevation: 0,
                  shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(13),
                  ),
                ),
                icon: const Icon(Icons.add_rounded, size: 18),
                label: const Text('Add'),
              ),
            ),
          ],
        );
      }

      return Row(
        children: [
          Expanded(child: field),

          const SizedBox(width: 8),

          _addButton(onAdd),
        ],
      );
    },
  );
}

// =============================================================================
// STEP 7 — SAFETY & SECURITY
// =============================================================================

class OwnerStepSafety extends StatefulWidget {
  final OwnerSectionEdit? edit;
  final String ownerEmail;
  final String ownerName;
  final String hostelName;
  final String hostelType;
  final String city;
  final String address;
  final String area;

  final double latitude;
  final double longitude;
  final int totalFloors;
  final int totalRooms;
  final int totalCapacity;
  final List<Map<String, dynamic>> roomTypes;
  final List<String> facilities;
  final bool messIncluded;
  final bool extraMessCharges;
  final String messCharges;
  final int mealsPerDay;
  final String mealType;
  final List<String> mealTimings;
  final List<String> menuItems;

  const OwnerStepSafety({
    super.key,
    this.edit,
    required this.ownerEmail,
    required this.ownerName,
    required this.hostelName,
    required this.hostelType,
    required this.city,
    required this.address,
    this.area = '',
    required this.latitude,
    required this.longitude,
    required this.totalFloors,
    required this.totalRooms,
    required this.totalCapacity,
    required this.roomTypes,
    required this.facilities,
    required this.messIncluded,
    required this.extraMessCharges,
    required this.messCharges,
    required this.mealsPerDay,
    required this.mealType,
    required this.mealTimings,
    required this.menuItems,
  });

  @override
  State<OwnerStepSafety> createState() => _OwnerStepSafetyState();
}

class _OwnerStepSafetyState extends State<OwnerStepSafety>
    with
        SingleTickerProviderStateMixin,
        OwnerDraftState<OwnerStepSafety>,
        OwnerSectionEditState<OwnerStepSafety> {
  @override
  OwnerSectionEdit? get sectionEdit => widget.edit;

  void _restoreEditSection(Map<String, dynamic> data) {
    final p = Map<String, dynamic>.from(data['mess_info'] as Map? ?? {});
    _attendance = p['attendance_system'] == true;
    _entryCard = p['entry_card_system'] == true;
    _cctv = p['cctv_installed'] == true;
    _warden = p['warden_onsite'] == true;
    _hasCurfew = p['has_curfew'] == true;
    final methods = p['attendance_methods'];
    _selectedAttendanceType = methods is List
        ? methods.map((e) => e.toString()).join(', ')
        : p['attendance_type']?.toString() ?? '';
    for (final key in _cctvAreas.keys.toList()) {
      _cctvAreas[key] = false;
    }
    for (final area in p['cctv_areas'] as List? ?? const []) {
      _cctvAreas[area.toString()] = true;
    }
    for (final key in _guardShifts.keys.toList()) {
      _guardShifts[key] = false;
    }
    for (final shift in p['guard_shifts'] as List? ?? const []) {
      _guardShifts[shift.toString()] = true;
    }
    final time = (p['curfew_time']?.toString() ?? '').split(':');
    if (time.length == 2) {
      final hour = int.tryParse(time[0]);
      final minute = int.tryParse(time[1]);
      if (hour != null &&
          minute != null &&
          hour >= 0 &&
          hour < 24 &&
          minute >= 0 &&
          minute < 60)
        _curfew = TimeOfDay(hour: hour, minute: minute);
    }
  }

  Future<void> _saveChanges() async {
    if (_attendance && _attendanceMethods.isEmpty) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('Select at least one attendance method or choose No.'),
        ),
      );
      return;
    }
    await saveSection({
      'mess_info': {
        'attendance_system': _attendance,
        'attendance_type': _attendance ? _attendanceType : 'None',
        'attendance_methods': _attendance
            ? _attendanceMethods.toList()
            : <String>[],
        'entry_card_system': _entryCard,
        'cctv_installed': _cctv,
        'cctv_areas': _cctv
            ? _cctvAreas.entries
                  .where((e) => e.value)
                  .map((e) => e.key)
                  .toList()
            : <String>[],
        'warden_onsite': _warden,
        'guard_shifts': _guardShifts.entries
            .where((e) => e.value)
            .map((e) => e.key)
            .toList(),
        'has_curfew': _hasCurfew,
        'curfew_time': _hasCurfew
            ? '${_curfew.hour.toString().padLeft(2, '0')}:${_curfew.minute.toString().padLeft(2, '0')}'
            : '',
      },
    });
  }

  @override
  String get draftEmail => widget.ownerEmail;
  @override
  String get draftStep => 'OwnerStepSafety';
  @override
  Map<String, dynamic> draftArguments() => {
    'ownerEmail': widget.ownerEmail,
    'ownerName': widget.ownerName,
    'hostelName': widget.hostelName,
    'hostelType': widget.hostelType,
    'city': widget.city,
    'address': widget.address,
    'area': widget.area,
    'latitude': widget.latitude,
    'longitude': widget.longitude,
    'totalFloors': widget.totalFloors,
    'totalRooms': widget.totalRooms,
    'totalCapacity': widget.totalCapacity,
    'roomTypes': widget.roomTypes,
    'facilities': widget.facilities,
    'messIncluded': widget.messIncluded,
    'extraMessCharges': widget.extraMessCharges,
    'messCharges': widget.messCharges,
    'mealsPerDay': widget.mealsPerDay,
    'mealType': widget.mealType,
    'mealTimings': widget.mealTimings,
    'menuItems': widget.menuItems,
  };
  @override
  Map<String, dynamic> draftFields() => {
    '_cctvAreaController': _cctvAreaController.text,
    '_attendance': _attendance,
    'attendanceType': _attendanceType,
    '_entryCard': _entryCard,
    '_cctv': _cctv,
    '_warden': _warden,
    '_hasCurfew': _hasCurfew,
    '_cctvAreas': _cctvAreas,
    '_guardShifts': _guardShifts,
    'curfew': [_curfew.hour, _curfew.minute],
  };
  @override
  void restoreDraftFields(Map<String, dynamic> d) {
    if (d.containsKey('_cctvAreaController')) {
      _cctvAreaController.text = d['_cctvAreaController'] as String;
    }
    if (d['attendanceType'] is String) {
      _selectedAttendanceType = d['attendanceType'];
    } else {
      final legacy = OwnerRegistrationDraft.read(
        widget.ownerEmail,
      )['OwnerStepRules']?['fields']?['_attendanceTypes'];
      if (legacy is Map) {
        for (final entry in legacy.entries) {
          if (entry.value == true)
            _selectedAttendanceType = entry.key.toString();
        }
      }
    }
    if (d.containsKey('_attendance')) {
      _attendance = d['_attendance'] as bool;
    }
    if (d.containsKey('_entryCard')) {
      _entryCard = d['_entryCard'] as bool;
    }
    if (d.containsKey('_cctv')) {
      _cctv = d['_cctv'] as bool;
    }
    if (d.containsKey('_warden')) {
      _warden = d['_warden'] as bool;
    }
    if (d.containsKey('_hasCurfew')) {
      _hasCurfew = d['_hasCurfew'] as bool;
    }
    if (d.containsKey('_cctvAreas')) {
      _cctvAreas.addAll(Map<String, bool>.from(d['_cctvAreas']));
    }
    if (d.containsKey('_guardShifts')) {
      _guardShifts.addAll(Map<String, bool>.from(d['_guardShifts']));
    }
    if (d.containsKey('curfew')) {
      _curfew = TimeOfDay(hour: d['curfew'][0], minute: d['curfew'][1]);
    }
  }

  String? _selectedAttendanceType;
  String get _attendanceType =>
      _selectedAttendanceType ?? 'QR-Based (StayBuddy)';
  Set<String> get _attendanceMethods => _attendanceType
      .split(', ')
      .where((method) => _attendanceOptions.containsKey(method))
      .toSet();
  static const _attendanceOptions = <String, IconData>{
    'QR-Based (StayBuddy)': Icons.qr_code_scanner_rounded,
    'Register-Based': Icons.menu_book_rounded,
    'Digital': Icons.smartphone_rounded,
    'Biometric': Icons.fingerprint_rounded,
  };
  bool _attendance = true;
  bool _entryCard = false;
  bool _cctv = true;
  bool _warden = true;
  bool _hasCurfew = true;

  TimeOfDay _curfew = const TimeOfDay(hour: 22, minute: 0);

  final Map<String, bool> _cctvAreas = {
    'Entrance': true,
    'Rooms': false,
    'Corridors': true,
    'Common Areas': true,
    'Parking': false,
  };
  final _cctvAreaController = TextEditingController();
  String? _cctvAreaError;

  void _addCctvArea() {
    final area = _cctvAreaController.text.trim();
    if (area.isEmpty || area.length > 80) {
      setState(
        () => _cctvAreaError = 'Enter a location name (up to 80 characters).',
      );
      return;
    }
    final existing = _cctvAreas.keys.where(
      (key) => key.toLowerCase() == area.toLowerCase(),
    );
    setState(() {
      final name = existing.isEmpty ? area : existing.first;
      _cctvAreas[name] = true;
      _cctvAreaError = null;
    });
    _cctvAreaController.clear();
    FocusScope.of(context).unfocus();
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(
          '$area added to CCTV coverage. You can add another area.',
        ),
      ),
    );
  }

  final Map<String, bool> _guardShifts = {
    'Day': false,
    'Night': true,
    '24 Hours': false,
  };

  late final AnimationController _anim;
  late final Animation<double> _fade;
  late final Animation<double> _slide;

  @override
  void initState() {
    super.initState();

    _anim = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 750),
    );

    _fade = CurvedAnimation(parent: _anim, curve: Curves.easeOut);

    _slide = Tween<double>(
      begin: 30,
      end: 0,
    ).animate(CurvedAnimation(parent: _anim, curve: Curves.easeOutCubic));

    _anim.forward();
    if (widget.edit != null) _restoreEditSection(widget.edit!.initialData);
  }

  @override
  void dispose() {
    _anim.dispose();
    _cctvAreaController.dispose();
    super.dispose();
  }

  void _setGuardShift(String key, bool value) {
    setState(() {
      if (key == '24 Hours') {
        _guardShifts['24 Hours'] = value;

        if (value) {
          _guardShifts['Day'] = false;

          _guardShifts['Night'] = false;
        }

        return;
      }

      _guardShifts[key] = value;

      if (value) {
        _guardShifts['24 Hours'] = false;
      }
    });
  }

  Future<void> _selectCurfew() async {
    final time = await showTimePicker(
      context: context,
      initialTime: _curfew,
      builder: (context, child) {
        return MediaQuery(
          data: MediaQuery.of(context).copyWith(size: const Size(390, 844)),
          child: Theme(
            data: Theme.of(context).copyWith(
              colorScheme: const ColorScheme.light(
                primary: AppTheme.teal,
                onPrimary: Colors.white,
                onSurface: _fieldText,
              ),
            ),
            child: child!,
          ),
        );
      },
    );

    if (time == null) return;

    setState(() {
      _curfew = time;
    });
  }

  @override
  Widget build(BuildContext context) {
    return _StepShell(
      editing: widget.edit != null,
      bottomBar: widget.edit == null
          ? null
          : OwnerSaveChangesBar(onSave: _saveChanges, saving: savingSection),
      step: 7,
      title: 'Safety &\nSecurity',
      subtitle: 'Show residents and guardians how your hostel stays secure.',
      anim: _anim,
      fade: _fade,
      slide: _slide,
      child: _GlassStepCard(
        icon: Icons.shield_rounded,
        title: 'Security Setup',
        subtitle: 'Configure monitoring and access controls',
        children: [
          _infoBox(
            'Guardians pay close attention to safety. A complete security profile helps build trust.',
          ),

          const SizedBox(height: 15),

          _yesNo('Attendance system available?', _attendance, (value) {
            setState(() {
              _attendance = value;
            });
          }),
          if (_attendance) ...[
            _label('Attendance methods', icon: Icons.how_to_reg_rounded),
            const Text(
              'Select all methods used at your hostel. Only QR-Based check-in is '
              'tracked inside StayBuddy (gate scans, curfew checks and alerts to '
              'guardians); the other methods are shown on your profile for information.',
              style: TextStyle(color: Colors.white70, fontSize: 12),
            ),
            const SizedBox(height: 8),
            ..._attendanceOptions.entries.map(
              (entry) => _check(
                entry.key == 'QR-Based (StayBuddy)'
                    ? entry.key
                    : '${entry.key} (information only)',
                _attendanceMethods.contains(entry.key),
                (enabled) => setState(() {
                  final methods = _attendanceMethods;
                  if (enabled) {
                    methods.add(entry.key);
                  } else {
                    methods.remove(entry.key);
                  }
                  _selectedAttendanceType = methods.join(', ');
                }),
                icon: entry.value,
              ),
            ),
            if (!_attendanceMethods.contains('QR-Based (StayBuddy)'))
              Container(
                margin: const EdgeInsets.only(top: 4),
                padding: const EdgeInsets.all(10),
                decoration: BoxDecoration(
                  color: const Color(0x33FFCA70),
                  borderRadius: BorderRadius.circular(12),
                  border: Border.all(color: const Color(0x66FFCA70)),
                ),
                child: const Row(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Icon(Icons.info_outline_rounded, color: Color(0xFFFFCA70), size: 18),
                    SizedBox(width: 8),
                    Expanded(
                      child: Text(
                        'Without QR-Based (StayBuddy), StayBuddy cannot record gate '
                        'check-ins, check curfew, or alert guardians about late or '
                        'missed returns.',
                        style: TextStyle(color: Colors.white, fontSize: 12),
                      ),
                    ),
                  ],
                ),
              ),
            const SizedBox(height: 12),
          ],

          _yesNo('Entry card / access system?', _entryCard, (value) {
            setState(() {
              _entryCard = value;
            });
          }),

          _yesNo('CCTV cameras installed?', _cctv, (value) {
            setState(() {
              _cctv = value;
            });
          }),

          if (_cctv) ...[
            const SizedBox(height: 5),

            _label('CCTV Coverage', icon: Icons.videocam_rounded),

            ..._cctvAreas.entries.map((entry) {
              return _check(entry.key, entry.value, (value) {
                setState(() {
                  _cctvAreas[entry.key] = value;
                });
              }, icon: _cctvAreaIcon(entry.key));
            }),
            TextField(
              controller: _cctvAreaController,
              style: const TextStyle(color: Color(0xFF183636)),
              cursorColor: AppTheme.teal,
              maxLength: 80,
              decoration: InputDecoration(
                labelText: 'Other CCTV location',
                hintText: 'e.g. Staircase, reception, rooftop',
                floatingLabelBehavior: FloatingLabelBehavior.never,
                filled: true,
                fillColor: Colors.white,
                labelStyle: const TextStyle(color: Color(0xFF425E5E)),
                hintStyle: const TextStyle(color: Color(0xFF526B6B)),
                counterStyle: const TextStyle(color: Colors.white70),
                errorStyle: const TextStyle(color: Color(0xFFFFB5B5)),
                errorText: _cctvAreaError,
                suffixIcon: IconButton(
                  tooltip: 'Add CCTV location',
                  onPressed: _addCctvArea,
                  icon: const Icon(Icons.add_circle, color: AppTheme.teal),
                ),
              ),
              onSubmitted: (_) => _addCctvArea(),
            ),
            ElevatedButton.icon(
              onPressed: _addCctvArea,
              style: ElevatedButton.styleFrom(
                backgroundColor: AppTheme.teal,
                foregroundColor: Colors.white,
                minimumSize: const Size(double.infinity, 48),
              ),
              icon: const Icon(Icons.add_location_alt_outlined),
              label: const Text('Add CCTV location'),
            ),
          ],

          _divider(),

          const SizedBox(height: 9),

          _yesNo('Is warden onsite?', _warden, (value) {
            setState(() {
              _warden = value;
            });
          }),

          const SizedBox(height: 4),

          _label('Security Guard Shifts', icon: Icons.security_rounded),

          ..._guardShifts.entries.map((entry) {
            return _check(
              entry.key,
              entry.value,
              (value) {
                _setGuardShift(entry.key, value);
              },
              icon: entry.key == 'Night'
                  ? Icons.dark_mode_outlined
                  : entry.key == 'Day'
                  ? Icons.light_mode_outlined
                  : Icons.all_inclusive_rounded,
            );
          }),

          _divider(),

          const SizedBox(height: 9),

          _yesNo('Is there a curfew time?', _hasCurfew, (value) {
            setState(() {
              _hasCurfew = value;
            });
          }),

          if (_hasCurfew) ...[
            const SizedBox(height: 5),

            _label('Curfew Time', icon: Icons.lock_clock_rounded),

            InkWell(
              onTap: _selectCurfew,
              borderRadius: BorderRadius.circular(14),
              child: Container(
                width: double.infinity,
                padding: const EdgeInsets.symmetric(
                  horizontal: 14,
                  vertical: 13,
                ),
                decoration: BoxDecoration(
                  color: Colors.white.withOpacity(0.94),
                  borderRadius: BorderRadius.circular(14),
                  border: Border.all(
                    color: AppTheme.tealMint.withOpacity(0.40),
                  ),
                ),
                child: Row(
                  children: [
                    Container(
                      width: 34,
                      height: 34,
                      decoration: BoxDecoration(
                        color: AppTheme.teal.withOpacity(0.10),
                        borderRadius: BorderRadius.circular(10),
                      ),
                      child: const Icon(
                        Icons.access_time_rounded,
                        color: _fieldIcon,
                        size: 18,
                      ),
                    ),

                    const SizedBox(width: 11),

                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            'Hostel curfew',
                            style: GoogleFonts.dmSans(
                              color: _fieldHint,
                              fontSize: 9,
                            ),
                          ),

                          const SizedBox(height: 2),

                          Text(
                            _curfew.format(context),
                            style: GoogleFonts.dmSans(
                              color: _fieldText,
                              fontSize: 14,
                              fontWeight: FontWeight.w800,
                            ),
                          ),
                        ],
                      ),
                    ),

                    const Icon(Icons.edit_rounded, size: 17, color: _fieldIcon),
                  ],
                ),
              ),
            ),
          ],

          const SizedBox(height: 20),

          if (widget.edit == null)
            _nextBtn(
              context,
              'Next: Rules & Policies',
              Icons.rule_rounded,
              OwnerStepRules(
                ownerEmail: widget.ownerEmail,
                ownerName: widget.ownerName,
                hostelName: widget.hostelName,
                hostelType: widget.hostelType,
                city: widget.city,
                address: widget.address,
                area: widget.area,
                latitude: widget.latitude,
                longitude: widget.longitude,
                totalFloors: widget.totalFloors,
                totalRooms: widget.totalRooms,
                totalCapacity: widget.totalCapacity,
                roomTypes: widget.roomTypes,
                facilities: widget.facilities,
                messIncluded: widget.messIncluded,
                extraMessCharges: widget.extraMessCharges,
                messCharges: widget.messCharges,
                mealsPerDay: widget.mealsPerDay,
                mealType: widget.mealType,
                mealTimings: widget.mealTimings,
                menuItems: widget.menuItems,
                attendanceSystem: _attendance,
                attendanceType: _attendance ? _attendanceType : 'None',
                entryCardSystem: _entryCard,
                cctvInstalled: _cctv,
                cctvAreas: (_cctv ? _cctvAreas : <String, bool>{}).entries
                    .where((e) => e.value)
                    .map((e) => e.key)
                    .toList(),
                wardenOnsite: _warden,
                guardShifts: _guardShifts.entries
                    .where((e) => e.value)
                    .map((e) => e.key)
                    .toList(),
                hasCurfew: _hasCurfew,
                curfewTime: _hasCurfew
                    ? '${_curfew.hour.toString().padLeft(2, '0')}:${_curfew.minute.toString().padLeft(2, '0')}'
                    : '',
              ),
              canContinue: () {
                if (_attendance && _attendanceMethods.isEmpty) {
                  ScaffoldMessenger.of(context).showSnackBar(
                    const SnackBar(
                      content: Text(
                        'Select at least one attendance method, or choose No for attendance.',
                      ),
                    ),
                  );
                  return false;
                }
                saveDraftNow();
                return true;
              },
            ),
        ],
      ),
    );
  }

  IconData _cctvAreaIcon(String area) {
    switch (area) {
      case 'Entrance':
        return Icons.login_rounded;

      case 'Rooms':
        return Icons.bed_outlined;

      case 'Corridors':
        return Icons.route_rounded;

      case 'Common Areas':
        return Icons.groups_outlined;

      case 'Parking':
        return Icons.local_parking_rounded;

      default:
        return Icons.videocam_outlined;
    }
  }
}

// =============================================================================
// STEP 8 — RULES & POLICIES
// =============================================================================

class OwnerStepRules extends StatefulWidget {
  final OwnerSectionEdit? edit;
  final String ownerEmail;
  final String ownerName;
  final String hostelName;
  final String hostelType;
  final String city;
  final String address;
  final String area;

  final double latitude;
  final double longitude;
  final int totalFloors;
  final int totalRooms;
  final int totalCapacity;
  final List<Map<String, dynamic>> roomTypes;
  final List<String> facilities;
  final bool messIncluded;
  final bool extraMessCharges;
  final String messCharges;
  final int mealsPerDay;
  final String mealType;
  final List<String> mealTimings;
  final List<String> menuItems;
  final bool attendanceSystem;
  final String attendanceType;
  final bool entryCardSystem;
  final bool cctvInstalled;
  final List<String> cctvAreas;
  final bool wardenOnsite;
  final List<String> guardShifts;
  final bool hasCurfew;
  final String curfewTime;

  const OwnerStepRules({
    super.key,
    this.edit,
    required this.ownerEmail,
    required this.ownerName,
    required this.hostelName,
    required this.hostelType,
    required this.city,
    required this.address,
    this.area = '',
    required this.latitude,
    required this.longitude,
    required this.totalFloors,
    required this.totalRooms,
    required this.totalCapacity,
    required this.roomTypes,
    required this.facilities,
    required this.messIncluded,
    required this.extraMessCharges,
    required this.messCharges,
    required this.mealsPerDay,
    required this.mealType,
    required this.mealTimings,
    required this.menuItems,
    required this.attendanceSystem,
    this.attendanceType = 'QR-Based (StayBuddy)',
    required this.entryCardSystem,
    required this.cctvInstalled,
    required this.cctvAreas,
    required this.wardenOnsite,
    required this.guardShifts,
    required this.hasCurfew,
    required this.curfewTime,
  });

  @override
  State<OwnerStepRules> createState() => _OwnerStepRulesState();
}

class _OwnerStepRulesState extends State<OwnerStepRules>
    with
        SingleTickerProviderStateMixin,
        OwnerDraftState<OwnerStepRules>,
        OwnerSectionEditState<OwnerStepRules> {
  @override
  OwnerSectionEdit? get sectionEdit => widget.edit;

  void _restoreEditSection(Map<String, dynamic> data) {
    final p = Map<String, dynamic>.from(data['mess_info'] as Map? ?? {});
    _lateEntry = p['late_entry_allowed'] == true;
    _parentNotif = p['parent_absence_notification'] == true;
    _finePolicy = p['fine_policy'] == true;
    _fineCtrl.text = p['fine_details']?.toString() ?? '';
    final policy = p['guest_policy']?.toString() ?? 'Not Allowed';
    for (final key in _guestPolicy.keys.toList()) {
      _guestPolicy[key] = key == policy;
    }
    for (final key in _paymentMethods.keys.toList()) {
      _paymentMethods[key] = false;
    }
    for (final method in p['payment_methods'] as List? ?? const []) {
      _paymentMethods[method.toString()] = true;
    }
    _rules
      ..clear()
      ..addAll((data['rules'] as List? ?? const []).map((e) => e.toString()));
  }

  Future<void> _saveChanges() async {
    await saveSection({
      'rules': List<String>.from(_rules),
      'mess_info': {
        'late_entry_allowed': _lateEntry,
        'parent_absence_notification': _parentNotif,
        'guest_policy': _guestPolicy.entries
            .firstWhere(
              (e) => e.value,
              orElse: () => const MapEntry('Not Allowed', true),
            )
            .key,
        'payment_methods': _paymentMethods.entries
            .where((e) => e.value)
            .map((e) => e.key)
            .toList(),
        'fine_policy': _finePolicy,
        'fine_details': _finePolicy ? _fineCtrl.text.trim() : '',
      },
    });
  }

  @override
  String get draftEmail => widget.ownerEmail;
  @override
  String get draftStep => 'OwnerStepRules';
  @override
  Map<String, dynamic> draftArguments() => {
    'ownerEmail': widget.ownerEmail,
    'ownerName': widget.ownerName,
    'hostelName': widget.hostelName,
    'hostelType': widget.hostelType,
    'city': widget.city,
    'address': widget.address,
    'area': widget.area,
    'latitude': widget.latitude,
    'longitude': widget.longitude,
    'totalFloors': widget.totalFloors,
    'totalRooms': widget.totalRooms,
    'totalCapacity': widget.totalCapacity,
    'roomTypes': widget.roomTypes,
    'facilities': widget.facilities,
    'messIncluded': widget.messIncluded,
    'extraMessCharges': widget.extraMessCharges,
    'messCharges': widget.messCharges,
    'mealsPerDay': widget.mealsPerDay,
    'mealType': widget.mealType,
    'mealTimings': widget.mealTimings,
    'menuItems': widget.menuItems,
    'attendanceSystem': widget.attendanceSystem,
    'attendanceType': widget.attendanceType,
    'entryCardSystem': widget.entryCardSystem,
    'cctvInstalled': widget.cctvInstalled,
    'cctvAreas': widget.cctvAreas,
    'wardenOnsite': widget.wardenOnsite,
    'guardShifts': widget.guardShifts,
    'hasCurfew': widget.hasCurfew,
    'curfewTime': widget.curfewTime,
  };
  @override
  Map<String, dynamic> draftFields() => {
    '_fineCtrl': _fineCtrl.text,
    '_ruleCtrl': _ruleCtrl.text,
    '_lateEntry': _lateEntry,
    '_parentNotif': _parentNotif,
    '_finePolicy': _finePolicy,
    '_rules': _rules,
    '_guestPolicy': _guestPolicy,
    '_paymentMethods': _paymentMethods,
  };
  @override
  void restoreDraftFields(Map<String, dynamic> d) {
    if (d.containsKey('_fineCtrl')) {
      _fineCtrl.text = d['_fineCtrl'] as String;
    }
    if (d.containsKey('_ruleCtrl')) {
      _ruleCtrl.text = d['_ruleCtrl'] as String;
    }
    if (d.containsKey('_lateEntry')) {
      _lateEntry = d['_lateEntry'] as bool;
    }
    if (d.containsKey('_parentNotif')) {
      _parentNotif = d['_parentNotif'] as bool;
    }
    if (d.containsKey('_finePolicy')) {
      _finePolicy = d['_finePolicy'] as bool;
    }
    if (d.containsKey('_rules')) {
      _rules
        ..clear()
        ..addAll(List<String>.from(d['_rules']));
    }
    if (d.containsKey('_guestPolicy')) {
      _guestPolicy.addAll(Map<String, bool>.from(d['_guestPolicy']));
    }
    if (d.containsKey('_paymentMethods')) {
      _paymentMethods.addAll(Map<String, bool>.from(d['_paymentMethods']));
    }
  }

  bool _lateEntry = false;
  bool _parentNotif = true;

  final Map<String, bool> _guestPolicy = {
    'Allowed': false,
    'Not Allowed': true,
    'With Permission': false,
  };

  final Map<String, bool> _paymentMethods = {
    'Cash': true,
    'Bank Transfer': false,
    'JazzCash': false,
    'EasyPaisa': false,
  };

  Future<void> _addPaymentMethod() async {
    var name = '';
    String? error;
    final result = await showDialog<String>(
      context: context,
      useRootNavigator: false,
      builder: (dialogContext) => StatefulBuilder(
        builder: (context, update) {
          void add() {
            final value = name.trim();
            if (value.isEmpty || value.length > 60) {
              update(
                () => error = 'Enter a method name (up to 60 characters).',
              );
              return;
            }
            Navigator.pop(dialogContext, value);
          }

          return AlertDialog(
            title: const Text('Other payment method'),
            content: TextField(
              autofocus: true,
              maxLength: 60,
              style: const TextStyle(color: Color(0xFF183636)),
              decoration: InputDecoration(
                labelText: 'Payment method name',
                hintText: 'e.g. Raast, SadaPay, NayaPay',
                labelStyle: const TextStyle(color: Color(0xFF425E5E)),
                hintStyle: const TextStyle(color: Color(0xFF526B6B)),
                errorText: error,
              ),
              onChanged: (value) => name = value,
              onSubmitted: (_) => add(),
            ),
            actions: [
              TextButton(
                onPressed: () => Navigator.pop(dialogContext),
                child: const Text('Cancel'),
              ),
              TextButton(onPressed: add, child: const Text('Add method')),
            ],
          );
        },
      ),
    );
    if (!mounted || result == null) return;
    final existing = _paymentMethods.keys.where(
      (key) => key.toLowerCase() == result.toLowerCase(),
    );
    final key = existing.isEmpty ? result : existing.first;
    setState(() => _paymentMethods[key] = true);
  }

  bool _finePolicy = false;

  final _fineCtrl = TextEditingController();

  final _ruleCtrl = TextEditingController();

  final List<String> _rules = [];

  late final AnimationController _anim;
  late final Animation<double> _fade;
  late final Animation<double> _slide;

  @override
  void initState() {
    super.initState();

    _anim = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 750),
    );

    _fade = CurvedAnimation(parent: _anim, curve: Curves.easeOut);

    _slide = Tween<double>(
      begin: 30,
      end: 0,
    ).animate(CurvedAnimation(parent: _anim, curve: Curves.easeOutCubic));

    _anim.forward();
    if (widget.edit != null) _restoreEditSection(widget.edit!.initialData);
  }

  @override
  void dispose() {
    _anim.dispose();

    _fineCtrl.dispose();
    _ruleCtrl.dispose();

    super.dispose();
  }

  void _selectGuestPolicy(String key) {
    setState(() {
      for (final item in _guestPolicy.keys) {
        _guestPolicy[item] = false;
      }

      _guestPolicy[key] = true;
    });
  }

  void _addRule() {
    final value = _ruleCtrl.text.trim();

    if (value.isEmpty) return;

    final exists = _rules.any(
      (rule) => rule.toLowerCase() == value.toLowerCase(),
    );

    if (exists) return;

    setState(() {
      _rules.add(value);

      _ruleCtrl.clear();
    });

    FocusScope.of(context).unfocus();
  }

  @override
  Widget build(BuildContext context) {
    return _StepShell(
      editing: widget.edit != null,
      bottomBar: widget.edit == null
          ? null
          : OwnerSaveChangesBar(onSave: _saveChanges, saving: savingSection),
      step: 8,
      title: 'Rules &\nPolicies',
      subtitle: 'Define hostel regulations and payment options.',
      anim: _anim,
      fade: _fade,
      slide: _slide,
      child: _GlassStepCard(
        icon: Icons.rule_rounded,
        title: 'Hostel Policies',
        subtitle: 'Set operational rules for residents',
        children: [
          _yesNo('Late entry allowed?', _lateEntry, (value) {
            setState(() {
              _lateEntry = value;
            });
          }),

          _yesNo('Guardian notified on absence?', _parentNotif, (value) {
            setState(() {
              _parentNotif = value;
            });
          }),

          _divider(),

          const SizedBox(height: 9),

          _label('Guest Policy', icon: Icons.people_rounded),

          ..._guestPolicy.entries.map((entry) {
            return _check(entry.key, entry.value, (_) {
              _selectGuestPolicy(entry.key);
            }, icon: _guestIcon(entry.key));
          }),

          _divider(),

          const SizedBox(height: 9),

          _label('Payment Methods', icon: Icons.payments_rounded),

          Wrap(
            spacing: 8,
            runSpacing: 8,
            children: _paymentMethods.entries.map((entry) {
              final selected = entry.value;

              return InkWell(
                onTap: () {
                  setState(() {
                    _paymentMethods[entry.key] = !selected;
                  });
                },
                borderRadius: BorderRadius.circular(12),
                child: AnimatedContainer(
                  duration: const Duration(milliseconds: 160),
                  padding: const EdgeInsets.symmetric(
                    horizontal: 12,
                    vertical: 9,
                  ),
                  decoration: BoxDecoration(
                    color: selected
                        ? AppTheme.teal
                        : const Color(0xFF011F21).withOpacity(0.50),
                    borderRadius: BorderRadius.circular(12),
                    border: Border.all(
                      color: selected
                          ? AppTheme.tealMint.withOpacity(0.42)
                          : Colors.white.withOpacity(0.10),
                    ),
                  ),
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Icon(
                        _paymentIcon(entry.key),
                        size: 14,
                        color: selected
                            ? Colors.white
                            : Colors.white.withOpacity(0.48),
                      ),

                      const SizedBox(width: 6),

                      Flexible(
                        child: Text(
                          entry.key,
                          style: GoogleFonts.dmSans(
                            color: selected
                                ? Colors.white
                                : Colors.white.withOpacity(0.64),
                            fontSize: 10,
                            fontWeight: FontWeight.w700,
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
              );
            }).toList(),
          ),

          const SizedBox(height: 12),
          OutlinedButton.icon(
            onPressed: _addPaymentMethod,
            style: OutlinedButton.styleFrom(
              foregroundColor: AppTheme.tealMint,
              side: const BorderSide(color: AppTheme.tealMint),
              minimumSize: const Size(double.infinity, 46),
            ),
            icon: const Icon(Icons.add_rounded),
            label: const Text('Add another payment method'),
          ),
          const SizedBox(height: 16),
          _divider(),
          _yesNo('Fine policy for violations?', _finePolicy, (value) {
            setState(() {
              _finePolicy = value;
            });
          }),

          if (_finePolicy) ...[
            const SizedBox(height: 3),

            _field(
              _fineCtrl,
              'e.g. PKR 500 for late entry',
              Icons.gavel_rounded,
              maxLines: 2,
            ),

            const SizedBox(height: 16),
          ],

          _label('Additional Rules', icon: Icons.rule_rounded),

          if (_rules.isNotEmpty) ...[
            ..._rules.map(
              (rule) => _addedItem(
                text: rule,
                icon: Icons.rule_rounded,
                onDelete: () {
                  setState(() {
                    _rules.remove(rule);
                  });
                },
              ),
            ),

            const SizedBox(height: 3),
          ],

          _responsiveAddRow(
            context: context,
            field: _field(
              _ruleCtrl,
              'e.g. No smoking on premises',
              Icons.add_rounded,
              action: TextInputAction.done,
              onSubmitted: (_) => _addRule(),
            ),
            onAdd: _addRule,
          ),

          const SizedBox(height: 20),

          if (widget.edit == null)
            _nextBtn(
              context,
              'Next: Photos & Videos',
              Icons.photo_library_rounded,
              OwnerStepImages(
                ownerEmail: widget.ownerEmail,
                ownerName: widget.ownerName,
                hostelName: widget.hostelName,
                hostelType: widget.hostelType,
                city: widget.city,
                address: widget.address,
                area: widget.area,
                latitude: widget.latitude,
                longitude: widget.longitude,
                totalFloors: widget.totalFloors,
                totalRooms: widget.totalRooms,
                totalCapacity: widget.totalCapacity,
                roomTypes: widget.roomTypes,
                facilities: widget.facilities,
                messIncluded: widget.messIncluded,
                extraMessCharges: widget.extraMessCharges,
                messCharges: widget.messCharges,
                mealsPerDay: widget.mealsPerDay,
                mealType: widget.mealType,
                mealTimings: widget.mealTimings,
                menuItems: widget.menuItems,
                attendanceSystem: widget.attendanceSystem,
                entryCardSystem: widget.entryCardSystem,
                cctvInstalled: widget.cctvInstalled,
                cctvAreas: widget.cctvAreas,
                wardenOnsite: widget.wardenOnsite,
                guardShifts: widget.guardShifts,
                hasCurfew: widget.hasCurfew,
                curfewTime: widget.curfewTime,
                attendanceType: widget.attendanceSystem
                    ? widget.attendanceType
                    : 'None',
                lateEntryAllowed: _lateEntry,
                parentAbsenceNotification: _parentNotif,
                guestPolicy: _guestPolicy.entries
                    .firstWhere((e) => e.value)
                    .key,
                paymentMethods: _paymentMethods.entries
                    .where((e) => e.value)
                    .map((e) => e.key)
                    .toList(),
                finePolicy: _finePolicy,
                fineDetails: _finePolicy ? _fineCtrl.text.trim() : '',
                additionalRules: List<String>.from(_rules),
              ),
            ),
        ],
      ),
    );
  }

  IconData _guestIcon(String value) {
    switch (value) {
      case 'Allowed':
        return Icons.check_circle_outline_rounded;

      case 'Not Allowed':
        return Icons.block_rounded;

      default:
        return Icons.verified_user_outlined;
    }
  }

  IconData _paymentIcon(String value) {
    switch (value) {
      case 'Cash':
        return Icons.payments_outlined;

      case 'Bank Transfer':
        return Icons.account_balance_outlined;

      case 'JazzCash':
        return Icons.phone_android_rounded;

      case 'EasyPaisa':
        return Icons.smartphone_rounded;

      default:
        return Icons.payments_outlined;
    }
  }
}
